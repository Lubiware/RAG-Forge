# RAG Forge — System Architecture

**Status:** Phase 0.3 proposal, not implementation evidence. [Requirements](REQUIREMENTS.md) define product behavior and priorities; the [README](../README.md) and [repository instructions](../AGENTS.md) govern project positioning and development constraints.

## 1. Architectural overview

RAG Forge is a domain-agnostic RAG engineering, evaluation, observability, and optimization platform. Technical documentation is a demonstration corpus, not an application dependency. Use a **modular monolith**: one local backend process owns use cases and jobs, with explicit component boundaries and replaceable infrastructure. This avoids coordinating distributed services for a single operator while retaining a testable execution path.

~~~mermaid
flowchart LR
    Operator[Local operator] --> Live[React live UI]
    Live --> API[Loopback FastAPI]
    API --> Services[Application services and job runner]
    Services --> RAG[Shared RAG execution]
    Services --> Ports[Storage and provider contracts]
    RAG --> Ports
    Ports --> SQLite[(SQLite)]
    Ports --> Qdrant[(Qdrant)]
    Ports --> Files[Local files]
    Ports --> Provider[Configured AI provider]
    Visitor[Public visitor] --> Replay[GitHub Pages replay UI]
    Replay --> Artifacts[Approved static recordings]
~~~

React/TypeScript/Vite render chat, traces, evaluations and experiments. FastAPI validates HTTP requests and serializes response models with Pydantic. Application services own ingestion, chat, evaluation, experiments and diagnostic queries. LangGraph coordinates retrieval and generation; LangChain integrates RAG components. Dependencies point from delivery to application contracts, with persistence and provider adapters implementing those contracts. Startup wires adapters; application logic does not import HTTP or infrastructure implementations.

Use Python 3.12, uv, FastAPI, Pydantic, LangChain, LangGraph, Qdrant, SQLite, OpenAI API, DeepEval, React, TypeScript, Vite, Pytest, Playwright, Locust, Ruff, Docker Compose, GitHub Actions and GitHub Pages. LangSmith and Ollama remain optional. Local live operation uses the operator's credentials. The separate public artifact cannot call the backend or an AI provider (FR-MODE-001, FR-MODE-002, NFR-MAINT-001, NFR-COST-002).

## 2. Repository and package structure

Proposed layout, not scaffolding:

~~~text
backend/                   Python project and committed uv.lock
  src/rag_forge/           Backend package
  tests/                   Unit, integration, API and workflow tests
frontend/                  React/TypeScript/Vite and committed JS lockfile
  src/                     Shared views; separate live and replay entry points
  tests/                   UI and Playwright tests
tests/fixtures/            Synthetic corpus and deterministic provider fixtures
tests/performance/         Locust workloads and measurement settings
data/corpus/               Acquisition manifests and approved corpus content
data/evaluation/           Curated golden datasets
artifacts/public/          Approved recordings, evaluation and benchmark exports
docs/                      Project and architecture documentation
.github/workflows/         Verification and static deployment workflows
compose.yaml               Local services; Dockerfiles alongside their services
.local/                    Ignored databases, files, traces and generated exports
data/local/                Ignored local data if needed
uploads/                   Ignored uploads if stored outside .local/
~~~

Keep packages coarse: **api** for HTTP; **config** for settings and composition; **ingestion** for document lifecycle; **retrieval** for search, ranking and context selection; **generation** for prompts, answers and checks; **orchestration** for graph state and routing; **evaluation** and **experiments** for their jobs; **observability** for events, logs and usage views; **persistence** for storage and migrations; and **providers** for external adapters. Start security validation and cost controls as focused modules invoked at their enforcement points, not standalone services (NFR-MAINT-001, NFR-DEPLOY-001).

## 3. Document ingestion architecture

1. **Receive and validate.** Resolve the target knowledge base server-side and spool bounded uploads to generated names. Validate declared format against content; bound bytes, pages, extraction time and text size. Extract text from PDF, TXT, Markdown and HTML without running scripts, following embedded links or fetching resources. Report empty, malformed and unsupported input explicitly. Initially target text-bearing PDFs; reject image-only PDFs with a clear extraction status. OCR is deferred pending scope and resource review.
2. **Identify and catalog.** Assign opaque document IDs; hash content (proposed SHA-256) and enforce digest uniqueness for current documents within a knowledge base in SQLite. Record media type, filename for display, provenance and extraction status. Identical uploads return the existing record and status; changed bytes represent distinct inputs unless a later versioning policy links them. Distinguish queued, running, ready, failed and deleting states.
3. **Stage and publish.** Chunk with versioned tokenizer, length and overlap settings; retain source locators and revision-scoped chunk IDs. Use metered embeddings and deterministic Qdrant point IDs. Record model/provider, dimensions, normalization and distance compatibility. Verify expected point writes and retrievability before activating the complete revision via SQLite; a staged revision is never queryable. Keep the prior ready revision until its readers drain. On restart, reconcile persisted job state, resume safe steps or discard incomplete projections. Never blindly replay an ambiguous paid operation.
4. **Delete or reindex.** Tombstone before deleting bytes or vectors so results and previews no longer resolve after deletion. Clean up idempotently; rebuild from eligible documents only and prevent publication against a superseded manifest or tombstone. Failed reindexing leaves the previous complete revision intact.

For the bundled corpus, pin upstream releases/commits and record stable source IDs, URLs, digest, version, license and attribution. Package only content approved for redistribution with required notices, or acquire it through a permitted pinned manifest workflow; omit sources without a clear basis. Synthetic fixtures are not the default demo corpus. Optional website and GitHub connectors would use the same ingestion services with public-source and provenance checks (FR-KB-001, FR-KB-002, FR-KB-003, FR-KB-004, FR-KB-005, FR-KB-006, FR-KB-007, NFR-SEC-002, NFR-REL-001).

## 4. Retrieval architecture

One retrieval contract takes a scoped query, pinned index revisions, metadata predicates and strategy settings; it returns ranked candidate references with scores and ranking stage. Start with dense Qdrant retrieval. Complete Core adds keyword search (proposed SQLite FTS with revision-scoped chunks), then hybrid retrieval using **reciprocal rank fusion** over bounded branch lists. Ranks avoid combining incompatible dense and keyword scores; retain constituent ranks, fusion settings and stable tie-breaking. Apply knowledge base, revision and metadata filters before ranking in each branch, then check authoritative visibility before returning evidence. Search across selected compatible bases; initially reject incompatible dense profiles rather than mix raw scores.

Keep candidate depth separate from final Top-K. Dense similarity, keyword rank, fused rank and optional reranker scores describe different operations; none is a calibrated probability. Advanced ranking reorders candidates, grading excludes irrelevant ones, and the evidence gate decides whether the remaining passages answer the question. Context selection deduplicates passages and fits available tokens after reserving prompt and answer space. Corrective retrieval can rewrite the query or change an allowed strategy without relaxing scope. Chat and evaluation consume the same retrieval contract throughout (FR-RAG-001, FR-RAG-002, FR-RAG-003, FR-RAG-004, FR-KB-006, NFR-PERF-001).

## 5. LangChain and LangGraph responsibilities

LangChain integrates prompt composition, model invocation and related RAG components. LangGraph owns typed state, node execution and conditional routing. Authorization, persistence and spending are application responsibilities. The MVP can invoke baseline components directly; Core adds the baseline graph, and Advanced adds decisions and stages rather than a separate pipeline (FR-RAG-005, FR-WF-001, FR-WF-002, FR-WF-003).

~~~mermaid
flowchart TD
    Prepare[Prepare query and scope] --> Retrieve[Retrieve and select context]
    Retrieve --> Enough{Sufficient evidence?}
    Enough -->|Yes| Generate[Generate grounded answer]
    Enough -->|No| Abstain[Insufficient evidence]
    Generate --> Complete[Complete without verification]
    Prepare -->|Error or deadline| Failed[Failed]
    Retrieve -->|Error or deadline| Failed
    Generate -->|Error or deadline| Failed
~~~

~~~mermaid
flowchart TD
    Prepare[Prepare query] --> Retrieve[Retrieve]
    Retrieve --> Rank[Rerank, grade and select context]
    Rank --> Enough{Sufficient evidence?}
    Enough -->|Yes| Generate[Generate or regenerate]
    Enough -->|No and correction allowed| Rewrite[Rewrite or adjust strategy]
    Rewrite --> Retrieve
    Enough -->|No and limit reached| Abstain[Insufficient evidence]
    Generate --> Verify[Check grounding]
    Verify -->|Supported| Complete[Complete with check passed]
    Verify -->|Unsupported and regeneration allowed| Generate
    Verify -->|Needs evidence and correction allowed| Rewrite
    Verify -->|Unsupported and no attempts left| Abstain
    Prepare -->|Error or deadline| Failed[Failed]
    Retrieve -->|Error or deadline| Failed
    Rank -->|Error or deadline| Failed
    Rewrite -->|Error or deadline| Failed
    Generate -->|Error or deadline| Failed
    Verify -->|Error or deadline| Failed
~~~

**Typed state:** request/trace IDs; original and current query; bounded history references; knowledge bases, filters and pinned revisions; effective config; candidates and selected chunk references with scores; evidence decision; draft, citations and verification result; correction/regeneration counters, total step budget, deadline, cancellation and sanitized error. No credentials or private reasoning in state. Preparation resolves history and scope; retrieval and ranking produce evidence; generation cites provided passages; verification checks references and assessable claim support. Judges are fallible: uncertain output is not verified. Charge counters before back edges, and check cancellation, deadline, step and spend limits before every node and provider attempt. Transient retries share the absolute deadline and ledger; disable or account for inner SDK retries. Terminal outcomes are completed (with explicit verification status), insufficient evidence, failed and cancelled. Content exhaustion abstains; infrastructure failure is not disguised as abstention.

## 6. Chat and streaming architecture

Persist conversations, ordered messages and feedback in SQLite. Snapshot selected knowledge bases, config and relevant history for each turn. History resolves follow-ups but cannot override scope or substitute for retrieved evidence. Citations carry immutable chunk/revision IDs and stable document/source IDs and locators; previews resolve through backend visibility checks, with removed evidence shown as unavailable. Link latency, reported token use and feedback to the completed response; show unknown usage explicitly.

Submit a request, then attach to a stream (proposed SSE). Events carry version, request/trace IDs, sequence, timestamp and typed payload: started, observable progress, optional answer delta, and one terminal event. **Without verification**, label deltas provisional and complete as unverified. **With verification**, stream progress immediately, hold draft text, and deliver checked text only after the gate passes. A rejected draft never becomes a verified or completed answer; exhausted verification falls back. “Verified” means a configured check passed, not that factual correctness is guaranteed.

Persist terminal status and final message before emitting the terminal event. A disconnected client shows incomplete until it retrieves durable status; an explicit cancel signal stops new steps and propagates where supported. An in-flight provider may still charge; reconcile even on cancellation. Never persist partial deltas as a completed assistant answer. Render sanitized Markdown and escaped code. Stream only application observations, not private model reasoning (FR-CHAT-001, FR-CHAT-002, FR-CHAT-003, FR-CHAT-004, FR-CHAT-005, NFR-UX-001).

## 7. Evaluation architecture

Chat and evaluation submit the same typed request to the shared RAG execution service and graph. Evaluation supplies case inputs and controlled history; **expected answers and sources go only to scoring**, never generation. Pin dataset, config and index revisions at batch start, persist each case result, and use durable per-case identity for recovery. Uncertain paid attempts require reconciliation rather than automatic resubmission.

Immutable golden versions contain stable case IDs, questions, expected answers or abstentions, source IDs, optional relevance annotations, tags and human review status. Validate schema, uniqueness and source references against the pinned corpus; reviewed baselines cannot silently include unreviewed cases. Cover answerable, unanswerable and controlled adversarial cases.

| Metric or result | Assessment |
| --- | --- |
| Recall@K, citation reference validity, abstention accuracy | Deterministic checks against ranked IDs, valid and scoped references, and expected outcome labels. A valid source reference does not establish semantic support. |
| Contextual precision and recall | Use annotated relevance where available; otherwise identify the method as judge-based. |
| Correctness, relevancy, faithfulness, unsupported claims and semantic citation support | DeepEval or explicit judge adapter; record model, rubric and settings. Compare with a human-labeled sample, examine disagreements by case type, and recalibrate on material changes. |
| Thresholds and status | Record scores and pass/fail, error, skipped or unavailable separately. Missing mandatory scores cannot imply a pass; denominators and incomplete cases are visible. |

Store comparator, tolerances, case evidence and metric methods in historical results. Dashboard shows case detail, evidence-linked failure hypotheses and comparable trends; incompatible runs are flagged. Export versioned reports containing dataset, corpora/indexes, effective config, models, judge and rubric IDs, metrics, software revision and relevant measurement conditions. No live evaluation runs without approval (FR-EVAL-001, FR-EVAL-002, FR-EVAL-003, FR-EVAL-004, FR-EVAL-005, FR-DASH-001, FR-DASH-002, FR-DASH-003, NFR-REPRO-001).

## 8. Observability and tracing

Assign request and trace IDs at admission. Persist structured node events in SQLite: execution order, routing reason codes, allowlisted inputs/outputs, safe evidence references or excerpts, search/rerank stage scores, rewrites, retries, durations and sanitized errors. Provider attempts carry operation ID, tokens and estimated cost or unknown status. Link traces by request to messages, evaluation results and experiment runs. Aggregate counts, outcome rates, percentiles, retries, retrieval duration and results, token use, estimated costs and budget progress by operation and time window without double counting. Structured logs default to IDs, operations and outcomes, not prompts.

Project and redact diagnostic fields **before persistence**, and apply additional allowlists for export and publication. Never include headers, secrets, raw private reasoning or full provider payloads. The custom inspector reads local events without LangSmith. Any future LangSmith exporter is opt-in, sanitized and disclosed as external processing (FR-TRACE-001, FR-TRACE-002, FR-TRACE-003, FR-OBS-001, FR-OBS-002, FR-OBS-003, NFR-PRIV-001).

## 9. Experimentation and benchmarking

Version experiment configuration and separate index-time settings (corpus, parser, tokenizer, chunk size/overlap and embedding profile) from query-time settings (strategy, Top-K, ranker, rewriting, grounding checks, retries, prompts, LLM and supported temperature). Require matching immutable indexes or staged reindexing for index-time changes; query-time changes reuse compatible indexes. Store requested and effective settings; flag unsupported options.

Run baseline and candidate through the same evaluation and RAG services. Pin dataset, corpus content, metric/judge definitions and measurement conditions; record intentional differences, cache state, concurrency, warm-up, environment and workload. Persist case-level and aggregate results and export side-by-side quality, latency, tokens and estimated cost with comparisons flagged when incompatible. Reproducibility is replaying inputs, settings and measurement protocol, not exact stochastic output. No benchmark baseline or performance target is claimed here (FR-EXP-001, FR-EXP-002, FR-EXP-003, NFR-PERF-001, NFR-REPRO-001).

## 10. Data and persistence architecture

~~~mermaid
erDiagram
    KNOWLEDGE_BASE ||--o{ DOCUMENT : owns
    KNOWLEDGE_BASE ||--o{ CORPUS_REVISION : versions
    CORPUS_REVISION ||--o{ INDEX_REVISION : indexes
    INDEX_REVISION ||--o{ CHUNK : scopes
    DOCUMENT ||--o{ CHUNK : yields
    CONVERSATION ||--o{ MESSAGE : contains
    MESSAGE ||--o{ CITATION : cites
    CITATION }o--|| CHUNK : references
    MESSAGE ||--o{ FEEDBACK : receives
    REQUEST |o--o| MESSAGE : produces
    RAG_CONFIG ||--o{ REQUEST : configures
    REQUEST ||--|| TRACE : records
    TRACE ||--o{ NODE_EVENT : contains
    REQUEST |o--o{ USAGE_RECORD : attributes
    DATASET_VERSION ||--o{ EVAL_CASE : defines
    DATASET_VERSION ||--o{ EVAL_RUN : pins
    EVAL_RUN ||--o{ CASE_RESULT : contains
    EVAL_CASE ||--o{ CASE_RESULT : scored_in
    REQUEST |o--o| CASE_RESULT : evaluates
    EXPERIMENT_CONFIG ||--o{ EXPERIMENT_RUN : configures
    EXPERIMENT_RUN |o--o{ EVAL_RUN : compares
~~~

| Store | Authority and contents |
| --- | --- |
| SQLite | IDs, metadata, revision manifests and active pointers, normalized text/chunks and keyword index, jobs, chats/citations/feedback, effective configs, requests, diagnostics, usage ledger, evaluation and experiment histories. |
| Qdrant | Rebuildable dense vector projection with revision/chunk IDs and filter payload. Never use it as the authority for deletion or publication. |
| Filesystem | Original uploads, approved corpus inputs and local exports; generated runtime artifacts stay in ignored roots. |

Use opaque IDs, version IDs for immutable snapshots, hashes for integrity, and relational constraints for linkage and idempotency. Corpus manifests pin document revisions; requests pin scoped index sets. A citation retains the source locator when a preview is removed. Use short SQLite transactions for job claims, final results and active pointers. Stage files and rename on the same volume; write deterministic vector points outside database transactions. There is **no cross-store atomic commit**: durable intent and idempotent reconciliation handle orphans and incomplete jobs. Recheck tombstones before using evidence or emitting results; stop or withhold stale in-flight output. Remove private content from previews and retained diagnostics per the deletion policy; preserve only allowed historical metadata. Use ordered committed schema migrations, foreign keys and prior-schema upgrade tests; rebuild vector projections when incompatible (FR-KB-005, FR-KB-006, NFR-REL-001, NFR-PRIV-001, NFR-REPRO-001).

## 11. API architecture

Proposed resources under a versioned local API base:

| Resource | Representative operations |
| --- | --- |
| Health | GET /health; GET /ready (bounded local checks; no paid calls) |
| Knowledge bases and indexing | GET/POST /knowledge-bases; POST /knowledge-bases/{id}/documents; GET /documents/{id}; GET /documents/{id}/chunks; POST /documents/{id}/reindex; DELETE /documents/{id} |
| Conversations and chat | POST /conversations; GET /conversations/{id}/messages; POST /conversations/{id}/requests; POST /messages/{id}/feedback |
| Citations and traces | GET /citations/{id}; GET /traces; GET /traces/{id} |
| Evaluation datasets and runs | POST /evaluation-datasets; GET /evaluation-datasets/{id}; POST /evaluation-datasets/{id}/versions; POST /evaluation-datasets/{id}/imports; POST /evaluation-runs; GET /evaluation-runs/{id}/cases; GET /evaluation-runs/{id}/export |
| Experiments | POST /experiment-configs; POST /experiment-configs/{id}/versions; POST /experiment-runs; GET /experiment-runs/{id}; GET /experiment-runs/{id}/export |
| Analytics, cost and config | GET /analytics; GET /usage; GET/PATCH /local-config (non-secret allowlist) |
| Execution | GET /jobs/{id}; POST /jobs/{id}/cancel; GET /requests/{id}; POST /requests/{id}/cancel; GET /requests/{id}/events |

Use bounded Pydantic request models and resolve scoped relationships server-side. Expose typed responses, paginated histories and a common error envelope with code, safe message, field errors where applicable and correlation ID. Asynchronous submissions return accepted status and a durable reference. Use a bounded in-process worker with persisted SQLite claims and status; explicit cancellation is cooperative. Start with one backend worker and no distributed queue, commercial authentication or tenancy. Prevent other origins from triggering local mutations, including browser requests targeting loopback (FR-KB-003, FR-CHAT-002, FR-EVAL-002, FR-EXP-003, FR-MODE-002, NFR-SEC-001).

## 12. Provider integration

Define narrow generation and embedding contracts: inputs carry model ID, request context, applicable parameters, limits and deadline; outputs carry typed answer or embeddings, effective model, usage and finish/error status, with provider operation ID when available. OpenAI integration uses LangChain where helpful and normalizes differences such as streaming, temperature and dimensions. Validate provider capability ahead of execution, do not silently change models, and coordinate timeout and retry handling in one policy. Use deterministic substitutes for generation, embeddings, reranking and evaluation; wrap DeepEval and optional reranking at the call/result boundary rather than inventing a universal plugin API. Ollama and local embeddings could later satisfy the same contracts without a hosted fallback (FR-RAG-005, FR-EVAL-002, FR-MODE-002, FR-MODE-003).

## 13. Security, privacy and cost controls

- **Local control:** Bind services to loopback or private Compose networking. Validate allowed hosts/origins and require same-origin protections for local mutations. Use backend-only environment or ignored local secret storage; no keys in frontend settings, diagnostics or exports. Enforce knowledge base and revision scope at retrieval and reference resolution. The single-user model is not isolation between OS users.
- **Untrusted content:** Treat uploads, history and model output as data. Apply upload, parser, context, output and concurrency bounds; validate structured outputs and cite only eligible passages. Sanitize rendering and never let document text change authorization, reach unrelated data or initiate provider operations. Prompt separation helps grounding but is not an authorization barrier. Disclose what may leave the device during embedding, answering and evaluation before external processing; redact before logging, tracing or export.
- **Paid work:** The **$20–$50** development API budget is a planning target, not authorization. Require explicit authorization for paid requests and live evaluations. Enforce batch, token, deadline, concurrency and retry bounds. Before each potentially billable attempt, estimate the upper usage cost from limits and applicable pricing, and reserve it in a SQLite transaction under a unique attempt ID; reject work if pricing or bounds are unavailable or headroom is insufficient. Reconcile provider-reported usage afterward. Keep a conservative hold for ambiguous sends or missing usage, disclose unknowns and avoid automatic resubmission. Ledger totals are estimates and application safeguards, **not guaranteed provider billing limits** (NFR-SEC-001, NFR-SEC-002, NFR-PRIV-001, NFR-COST-001, NFR-REL-001).

## 14. Public replay architecture

Use independent Vite entry points/build configurations. The live entry imports the local API adapter; the public entry imports only a read-only static adapter and approved same-origin recordings. Share presentation and portable schemas, not live transport or config. GitHub Pages shows clearly labeled recorded **chatbot responses, source citations, execution traces, evaluation results and benchmark comparisons**. It has no provider credentials, live inference client, callable paid proxy, uploads or private runtime artifacts.

Capture artifacts from actual authorized executions locally. Export a versioned minimal recording, sanitize sensitive content and metadata, review corpus redistribution and diagnostic details, then promote reviewed recordings to an explicit build allowlist. Verify bundle dependency/asset manifests, scan for secrets and exercise all replay flows with network assertions; publish only the static result. No runtime route can initiate paid work. The ongoing public hosting and visitor API expense targets are both **$0** (FR-MODE-001, NFR-COST-002, NFR-DEPLOY-001).

## 15. Testing architecture

Pytest covers unit, API and integration paths: validation, retrieval ranking and reference metrics, ingestion/index lifecycle, persistence recovery, provider contracts and concurrent cost admission. LangGraph node and transition tests force success, correction, abstention, timeout and terminal failures. Use deterministic embedding and judge substitutes for ordinary regressions, and controlled adversarial documents for assurance that scopes and rendering protections hold without model cooperation. Playwright covers local chat/streaming, diagnostic and evaluation UI, accessibility states, and public isolation. Locust exercises documented workloads and resource limits; fault injection tests partial writes, interrupted jobs and provider errors. Standard CI is secret-free and blocks outbound AI calls; paid performance runs and live LLM evaluations require separate explicit approval. Phase 0.4 owns the detailed inventory and coverage strategy (NFR-TEST-001, NFR-CI-001, NFR-PERF-001).

## 16. Deployment and development architecture

Initially run **Qdrant in Docker Compose** with a persistent volume; run FastAPI in a locked uv environment and Vite locally. Bind API and any published Qdrant port to loopback, with an explicit dev origin or proxy. Later Compose runs frontend, API and Qdrant, exposing intended local ports only and placing Qdrant on a private service network. Persist SQLite and local uploads/exports separately from Qdrant data. Use documented safe environment templates, backend-only credentials, and isolated temporary storage for tests. Commit Python and JS lockfiles and use locked installs.

GitHub Actions separates standard checks (Ruff, backend/frontend tests, integration checks and build verification) from replay deployment. Pages receives only the approved static artifact, with deployment permissions scoped to that workflow. Do not run provider-backed capture or evaluations in PR checks or Pages builds (NFR-CI-001, NFR-DEPLOY-001, FR-MODE-001).

## 17. Incremental implementation strategy

| Milestone | Exit criteria |
| --- | --- |
| First working MVP | Minimal ingestion, embeddings and scoped Qdrant retrieval, functional LangChain-based RAG through FastAPI, grounded responses/citations and basic deterministic verification. This is not complete Core. |
| Complete Core | All Core requirements: approved corpus and document lifecycle, dense/keyword/hybrid retrieval, baseline LangGraph and streaming, traces, usage, golden evaluations and diagnostic UI, replay demo and local deployment. A documented offline orchestration procedure can produce an authorized real benchmark comparison for the demo before interactive experiments ship. |
| Portfolio release | All Core and Advanced requirements, including corrective graph, grounding verification, interactive experiments, comparative views and meaningful real evaluation and benchmark evidence from authorized runs. Optional connectors, LangSmith and local models are not release gates. |

## 18. Architecture decisions and trade-offs

| Decision and context | Proposed choice and alternative | Rationale and trade-off | Validation or reconsideration | Requirements |
| --- | --- | --- | --- | --- |
| ADR-01: Single-user deployment | Modular monolith with durable local jobs, not microservices and a distributed queue. | Keeps deployment and policy ownership simple; one process is a scaling and failure boundary. | Test restart recovery; revisit only if measured backlog or isolation needs warrant it. | NFR-MAINT-001, NFR-REL-001, NFR-DEPLOY-001 |
| ADR-02: Index integrity | SQLite gates staged publication; Qdrant is a projection rather than the authority for in-place updates. | Prevents partial indexes becoming visible; temporarily duplicates storage and needs reconciliation. | Inject interruption at each publication stage and verify tombstones and stale-reader behavior. | FR-KB-005, FR-KB-006, NFR-REL-001 |
| ADR-03: Hybrid ranking | Rank fusion rather than raw-score blending. | Avoids premature calibration; discards score magnitude and is sensitive to candidate depth. | Compare Recall@K and latency against each branch; inspect corpus-specific misses. | FR-RAG-001, FR-RAG-002, NFR-PERF-001 |
| ADR-04: Checked streaming | Stream progress while buffering drafts for verification rather than streaming and retracting them. | Keeps unsupported text out of the verified answer path; increases time to first answer text. | Verify responsive progress, failed grounding and interruption in browser tests. | FR-CHAT-002, FR-WF-002, NFR-UX-001 |
| ADR-05: Evaluation parity | Invoke the same graph, not a parallel evaluation RAG implementation. | Measures production-intended behavior; needs disciplined separation of scoring data. | Compare deterministic chat/eval executions with identical inputs and audit provenance. | FR-EVAL-002, FR-EXP-003, NFR-REPRO-001 |
| ADR-06: Spending uncertainty | Reserve and reconcile by attempt, not retrospective alerts only. | Controls concurrent admissions; unknown usage can retain budget holds. | Test races, missing prices and ambiguous sends; review reconciliation with authorized run evidence. | FR-OBS-002, NFR-COST-001 |
| ADR-07: Public isolation | Separate static replay build, not a server-side live toggle. | Removes paid capability from deployment; recordings need deliberate curation. | Inspect emitted dependency graph, asset manifest and browser traffic before publication. | FR-MODE-001, NFR-COST-002 |

**Unresolved decisions:** Corpus redistribution and acquisition coverage, OCR scope, FTS availability and index retention, rank fusion settings and grounding thresholds, event reconnect behavior beyond status recovery, diagnostic redaction/retention, judge calibration and comparison tolerances, benchmark workloads, pricing provenance and uncertain-reservation recovery. At scaffolding, validate Python 3.12 compatibility across FastAPI/Pydantic, LangChain/LangGraph and DeepEval/OpenAI integration; Qdrant client/server compatibility; and frontend tooling and Pages base paths. Select and lock exact versions then, not in this design.
