# RAG Forge

**Build. Evaluate. Observe. Optimize.**

RAG Forge is an open-source, domain-agnostic platform for engineering, evaluating, observing, and optimizing retrieval-augmented generation (RAG) systems.

**Status: Active development.** The local API supports a deterministic fixture query when explicitly configured. The broader RAG capabilities below are planned.

## Objectives

- Build configurable RAG workflows that ground answers in sources across different domains.
- Make retrieval and generation decisions inspectable so failures can be traced to specific workflow steps.
- Compare configurations with reproducible evaluations and benchmarks that measure quality, latency, token usage, and cost.
- Use automated tests to catch software and AI regressions without relying on paid services in standard CI.

## Planned capabilities

- **Conversation and knowledge bases:** Grounded conversational responses with source citations, configurable document ingestion, bundled and versioned documentation for the technologies used by RAG Forge, and user uploads from arbitrary domains.
- **Retrieval and orchestration:** Semantic, keyword, and hybrid search with reranking. LangChain integration and stateful LangGraph workflows with conditional routing, corrective retrieval, query rewriting, grounding verification, and bounded retries.
- **Observability and optimization:** Execution traces, node-level workflow inspection, configuration experiments and benchmarks, and monitoring for latency, token usage, and cost.
- **Evaluation and quality:** Golden datasets, automated DeepEval evaluations, an evaluation dashboard with detailed failure analysis, adversarial AI security testing, and conventional software and regression tests in CI/CD.

## Planned technology stack

| Area | Technologies |
| --- | --- |
| Backend and tooling | Python 3.12, uv, FastAPI, Pydantic |
| RAG and orchestration | LangChain, LangGraph, OpenAI API |
| Persistence | Qdrant, SQLite |
| Frontend | React, TypeScript, Vite |
| Evaluation and testing | DeepEval, Pytest, Playwright, Locust |
| Linting, packaging, and delivery | Ruff, Docker, Docker Compose, GitHub Actions, GitHub Pages |

LangSmith and Ollama may be added later as optional integrations.

## Public demo and local usage

The planned GitHub Pages demo will replay approved recordings of real responses, source citations, execution traces, evaluation results, and benchmark comparisons. It will not run live AI requests or give visitors access to the maintainers' paid API resources. Ongoing hosting and visitor API expense targets are both $0.

Live functionality is intended to run locally with credentials supplied by the user (bring your own key). Credentials must stay out of the repository and public demo. Standard CI will use deterministic tests and mocked providers rather than paid AI API calls.

The initial $20–$50 development API budget is a planning target, not authorization to spend.

## Run the local API

With Docker Desktop running and uv installed, start Qdrant from the repository root:

```sh
docker compose up -d qdrant
```

The `qdrant` service uses `qdrant/qdrant:v1.20.3` with the locked Python client `1.20.1`. Both are on the [same Qdrant minor release](https://qdrant.tech/documentation/upgrades/). Compose publishes only the HTTP port at `127.0.0.1:6333`, disables telemetry, and keeps storage in the project-scoped `qdrant_storage` named volume. From the root, run `docker compose stop qdrant` to stop it without deleting data.

Start FastAPI in a separate terminal:

```sh
cd backend
uv sync --locked
uv --offline run --locked uvicorn rag_forge.api:create_app --factory --host 127.0.0.1 --port 8000 --no-proxy-headers
```

The API serves `/health`, `/ready`, `/openapi.json`, and interactive docs at `/docs`. Health returns HTTP 200 while the API is running. Readiness returns HTTP 200 when SQLite and Qdrant are usable, or HTTP 503 without internal details if either check fails or times out. SQLite initialization failure prevents startup; an offline Qdrant server instead makes the running API not ready. No credentials or AI services are needed.

| Environment variable | Default and validation |
| --- | --- |
| `RAG_FORGE_SQLITE_PATH` | Repository-root `.local/rag-forge.sqlite3` for the checkout, independent of the working directory; installed wheels use `~/.local/share/rag-forge/rag-forge.sqlite3`. Overrides must be absolute file paths. |
| `RAG_FORGE_QDRANT_URL` | `http://127.0.0.1:6333`. Only plain HTTP to the literal loopback address with an explicit port is accepted; no proxy, credentials, or redirects. |
| `RAG_FORGE_READINESS_TIMEOUT_SECONDS` | Shared deadline of `1.0` second; greater than zero and at most five seconds. |

SQLite is authoritative; Qdrant is a rebuildable projection. SQLite applies versioned migrations at startup; it uses the default rollback journal for this single-user, short-transaction workload. WAL is deferred until concurrent writes justify it. Local SQLite connections enforce foreign keys and bound lock waits to 100 ms.

From the backend directory after locked sync:

```sh
uv --offline run --locked pytest
uv --offline run --locked pytest -m qdrant_integration
```

The first command needs no container. Run the second only while the local Compose service is running; it checks SDK connectivity, the server version, and scoped indexing in a temporary fixture collection.

## Controlled fixture ingestion

The backend can ingest explicitly supplied UTF-8 `text/plain` fixtures through the [fixture ingestion service](backend/src/rag_forge/ingestion/service.py), not through HTTP. It uses injected deterministic vectors, temporary or local SQLite metadata, and an explicitly named Qdrant fixture collection. To run the credential-free smoke checks, run these from the backend directory after locked sync:

```sh
uv --offline run --locked pytest tests/test_fixture_text.py tests/test_fixture_ingestion.py tests/test_sqlite.py
# With the local Qdrant Compose service running:
uv --offline run --locked pytest -m qdrant_integration
```

- **Text and locators:** Input is limited to 64 KiB and 32,768 normalized Unicode code points. Decode UTF-8 strictly and convert CRLF and CR to LF; otherwise preserve text. `lf-codepoints-v2` uses fixed-size windows (default 512 code points, overlap 64; maximum size 4,096) and examines at most 128 windows, including discarded whitespace-only windows. Retained passages are not trimmed. Chunk locators remain half-open offsets into normalized text, not byte offsets or model tokens. Display filenames are never interpreted as paths.
- **Identity and publication:** SQLite records the original-byte SHA-256 digest per knowledge base, source metadata, and opaque document and revision IDs. Ordinal-based UUIDv5 chunk IDs also serve as Qdrant point IDs. SQLite publishes a revision only after Qdrant acknowledges the write and the staged IDs and payloads match. Qdrant stores normalized cosine vectors and identifiers, not passage text. A bounded inspection filters by knowledge base and SQLite-ready revisions before ranking, then checks the selected references in SQLite again.
- **Current limits:** Document and query embeddings each have a one-second cooperative asyncio timeout. Document timeouts record a failed revision without writing vectors; query timeouts skip ranking. Caller cancellation still propagates, and Python cancellation does not stop arbitrary native or remote work. A base is bound to its first collection/model/dimension profile; use a distinct model ID when fixture vectors change. A concurrent duplicate is rejected while its first revision is staged; a later identical request with the same effective configuration reuses the ready revision and original source metadata. A recorded failure allows one retry with a new revision; an interrupted staged revision fails closed. Older chunking versions, changed configuration, missing-projection repair, and production reindexing or deletion need later lifecycle work. This is not real upload support, model-quality evidence, or the complete retrieval service.

## Deterministic query MVP

`POST /query` accepts a JSON question, one to four distinct `knowledge_base_ids`,
and optional `top_k` (1–20, default 5), `min_similarity` (−1 to 1, default 0.5),
and `context_chars` (1–8,000, default 6,000). The only strategy is `semantic`.
Questions are limited to 1,024 characters. Request bodies must be valid UTF-8
JSON with no duplicate object keys. They are limited to 16 KiB and have a
two-second body-read deadline; invalid input is rejected before retrieval or
generation without echoing the submitted data.
The default app returns HTTP 503 with `{"error":"query_unavailable"}`; it does not
load credentials or instantiate a generator. Local fixture composition injects a
[shared query service](backend/src/rag_forge/query.py) into the app factory.

| HTTP status | Meaning |
| --- | --- |
| 200 | `completed` with citations, or `insufficient_evidence` without an answer |
| 400 / 403 | Rejected Host / Origin |
| 408 / 413 | Request body timeout / size limit |
| 422 | Invalid request or unknown/incompatible knowledge-base scope |
| 409 / 502 | Evidence changed during execution / invalid generation output |
| 503 / 504 | Unconfigured or failed execution / cooperative execution deadline exceeded |

The query snapshots the selected bases and ready revisions in SQLite. Qdrant
filters the exact base/revision pairs **before** cosine top-K ranking; SQLite
then resolves eligible passages. Scores are dense cosine similarities, not
probabilities. Ties within returned candidates use chunk IDs; tied points outside
Qdrant's top-K cutoff are not guaranteed to be selected. Bases must share the
configured collection, model, dimensions and cosine normalization.

Evidence selection uses an inclusive threshold and takes at most five whole
passages in ranked order, skipping passages that do not fit. The context budget
counts the escaped JSON evidence array, including IDs and delimiters, not
model tokens; the separately bounded question and fixed system text are extra.
If nothing qualifies, no generation is attempted.

LangChain Core formats fixed system and user message roles; the question and
selected evidence are JSON data inside the user message. The formatted messages
go directly to the injected generator once, without traced runnable execution or
external callbacks. LangSmith is a transitive dependency only; its pytest plugin
is disabled. Output must be a bounded JSON answer with valid Unicode and unique supplied
chunk IDs, or an explicit abstention. SQLite visibility is checked again before
returning; citation text, names and half-open offsets come from SQLite. A citation
is structurally validated, not semantically verified (`grounding_status: "not_performed"`).
Prompt formatting is not a prompt-injection security boundary.

After locked sync, run the credential-free API smoke from the backend directory
with the local Compose Qdrant service running:

```sh
uv --offline run --locked pytest -m qdrant_integration -k deterministic_query_api_end_to_end -s
```

The smoke test uses a temporary database and collection. Its scripted answer
is “It opens at nine.”, citing `hours.txt` with a fixture cosine score of approximately
0.6. A second question abstains without another generation call. These are
controlled fixture results, not live model output. The MVP has cooperative
deadlines (eight seconds total, one for query embedding and two for generation),
no retry or fallback, and no capability to stop arbitrary native or remote
work. No conversations, paid provider, or semantic judge are enabled.

## Paid-operation safeguards (fake transport only)

Paid mode is disabled by default and the application budget defaults to zero.
The backend-only loader accepts `RAG_FORGE_PAID_MODE=true` and
`RAG_FORGE_PAID_CREDENTIAL` as an explicit pair when a paid executor is
composed. It validates the key's shape locally, has no fallback or validation
probe, and excludes the secret from configuration dumps. The normal API does
not load this configuration or compose a paid executor. Do not set real keys
to run these checks.

- **Browser boundary:** `POST /local/request-binding` requires the exact matching
  loopback Host and Origin on port 8000, and `X-RAG-Forge-Local: 1`. It returns an
  in-memory random token with `Cache-Control: no-store`. The guard for sensitive
  routes also requires that token in `X-RAG-Forge-Request-Token`, never the URL.
  It changes when the app instance restarts. There are no HTTP approval,
  execution, or reconciliation routes. `POST /query` is still fixture-only and
  must use the guard before any paid-capable service is wired to it. This is
  browser request binding, not authentication against same-user processes.
- **Disclosure and approval:** The backend derives a preview for document
  embedding, query embedding, or generation from the effective workload and
  trusted price schedule. It discloses data categories, provider/model, bounds,
  deadline and the upper estimate. An explicit acknowledgment of the canonical
  preview binds the request, scoped revisions, payload fingerprints, limits and
  price terms to a random credential-configuration ID, not a hash of the key.
  Reloading the credential configuration or restarting invalidates prior
  send authorization, even if the key text is unchanged. SQLite permits one
  approval per request ID, so another explicitly approved run needs a new
  request ID. Replaying an acknowledgment cannot reset its limits. Existing
  attempts remain inspectable and reconcilable without a credential.
  Local storage does not imply local AI processing. No uploaded
  data or raw prompts are stored in the financial ledger; fingerprints are not
  encryption and local database access still matters.
- **Admission and settlement:** SQLite v3 pins the price of each attempt and
  serializes admission with `BEGIN IMMEDIATE`. The first grant pins the local
  budget policy to the database; restarting does not reset spent or held amounts.
  One unique attempt ID and a strictly positive committed hold are required
  before submission. A hold may exactly consume the available headroom; no
  new attempt can reserve against an exhausted budget. Free deterministic
  operations bypass this boundary.
  Known usage releases unused headroom or records an overrun; trusted zero-charge
  evidence releases the hold; unknown usage retains it. A reliable late report
  can settle a hold without reopening eligibility. Unknown attempts are not
  retried automatically. Summaries distinguish known use, held and settled
  estimates, and unknown usage. No raw provider errors or credentials are stored.
- **Fictional example:** At 1.5 USD nanodollars per input token, four bounded
  fixture tokens reserve 6 nanodollars. A reliable two-token report settles 3
  and releases 3; a missing report keeps the 6-unit hold. The fixture counts
  UTF-8 bytes as simulated input tokens, not real model tokens. Estimates use
  integer USD nanodollars and round fractional token charges up. They are not
  provider invoices or guaranteed billing caps.

The commit that changes an attempt from `reserved` to `in_flight` is the local
submission decision. Revocation committed before that decision prevents
admission; revocation afterward cannot recall it. Observed cancellation or
deadline expiry before invoking the transport prevents dispatch, but a cancelled
SQLite await can still commit in its worker. Such holds are retained, not blindly
sent or released on restart. There is no atomic transaction spanning SQLite and
external transport, and cancellation and deadlines are cooperative. Task 2.4
demonstrates payload and accounting controls with intercepted requests below.
The first-call gate remains open and Task 2.5 requires separate explicit
authorization.

The unmerged Task 2.3 revision updates migration v3 in place. If you initialized
a disposable database with an earlier v3 draft, use a fresh SQLite path to test
this revision. No existing database is rewritten or reset automatically.

From the backend directory, run the safeguards tests with Qdrant stopped:

```sh
uv --offline run --locked pytest tests/test_spending.py tests/test_request_binding.py tests/test_sqlite.py
```

## OpenAI adapters (intercepted verification only)

The local API still starts without paid settings and never constructs an
OpenAI client. Paid mode is off and the application budget is zero by default.
The backend-only [composition service](backend/src/rag_forge/providers/openai_adapter.py)
uses the official [OpenAI SDK 2.38.0](https://github.com/openai/openai-python/releases/tag/v2.38.0)
and requires an explicit HTTP transport factory. The Task 2.4 harness supplies
an in-process interceptor; there is no live HTTP route, provider probe, fallback,
or default external transport.

| Model | Request and enforceable bounds | Standard text price per million tokens |
| --- | --- | --- |
| [text-embedding-3-small](https://developers.openai.com/api/docs/models/text-embedding-3-small) | Embeddings, 1–1,536 selected dimensions; up to 32 items locally, 8,192 input tokens per item and 300,000 aggregate at the API. Each text is validated locally and a full 8,192-token allowance is reserved per item. | $0.02 input |
| [gpt-4o-mini-2024-07-18](https://developers.openai.com/api/docs/models/gpt-4o-mini) | Chat Completions preserves the existing message roles and JSON-object response. The 128,000-token context is the conservative input estimate, including framing; `max_completion_tokens` caps all output at a configured 1–2,048 tokens. One text completion; no tools, streaming, or optional storage. | $0.15 input; $0.60 output |

The generation estimate intentionally reserves the entire context, not an
approximate tokenizer count or a guessed message-framing overhead. Local UTF-8
payload limits are size checks, not token pricing; the embedding route uses
the documented model limit, and generation prices its output cap separately.
No tokenizer or tokenizer download is needed. The ledger enforces these
bounds against the explicitly configured application and approval limits.
The catalog `openai-standard-2026-12-17` uses prices reviewed on that date
(not a provider-specified effective date), integer USD nanodollars,
upward rounding, Standard processing and no caching discounts or speculative
credits. It fails closed on January 14, 2027, the [announced shutdown date](https://developers.openai.com/api/docs/deprecations#upcoming-deprecations)
of the selected snapshot. Recheck models, pricing and account eligibility
before Task 2.5; there is no automatic refresh or substitution. Disabling
`store` does not eliminate all provider-side retention.

**Prepared authorization only.** For ingestion, stage the fixture in SQLite,
review the exact staged chunk disclosure and explicitly acknowledge it before
embedding and publishing. For a controlled query, prepare both the question
and the exact LangChain messages based on known eligible passages from SQLite
before issuing one approval. The actual RAG run rebuilds the approved payload
and checks the selected evidence and revision scope. If retrieval produces a
different prompt, no generation is sent; any query embedding that already ran
is still accounted for. Each run keeps its request ID and each send has a
distinct attempt ID. Arbitrary post-retrieval content is not preapproved and
there is no automatic reapproval or general staged-approval UI.

**Dispatch and accounting.** The shared paid executor reserves and commits send
eligibility before producing a one-use permit. The HTTP guard compares the SDK
method, official endpoint, headers and canonical encoded body with that permit.
The SDK uses only backend BYOK; inherited routing values are overridden or
rejected, proxy inheritance and redirects are disabled, SDK retries are zero,
and wire logging is disabled. The injected transport is trusted process code;
a future live transport must itself disable retries and proxy inheritance. The
one-second embedding, two-second generation, and eight-second query deadlines
remain in place and can end an attempt before its approval deadline. The
dispatch guard is not a sandbox against code executing in the backend process.

Known usage settles pinned prices even when the result is unusable or over
the reservation. Results are withheld when settlement fails or usage is
ambiguous. Missing usage, transport failures, and HTTP errors (including
authentication failures and rate limits) do not establish zero charge; they
retain a hold. An SDK request stopped by the final guard before forwarding can
settle as unsent. Citations still come from SQLite; successful structured
parsing does not establish semantic grounding.

From the backend directory, with no provider credentials:

```sh
uv --offline run --locked pytest tests/test_openai_adapter.py tests/test_spending.py
# With the explicit local Qdrant service running:
uv --offline run --locked pytest -m qdrant_integration -k intercepted_openai -s
```

## Backend checks

The [provider interfaces](backend/src/rag_forge/providers/contracts.py) define async document/query embeddings and typed message-based generation. For tests and controlled development, explicitly inject the [deterministic substitutes](backend/src/rag_forge/providers/deterministic.py): embeddings look up known vectors, and generation consumes scripted responses and captures requests. These fixtures use no credentials, are not a live-provider fallback, and do not measure model quality or usage.

From the backend directory, run the same checks as the [backend CI workflow](.github/workflows/backend.yml):

```sh
uv sync --locked
uv --offline run --locked ruff check .
uv --offline run --locked ruff format --check .
uv --offline run --locked pytest
```

CI runs on relevant pushes to main and pull requests, without Docker or AI credentials. During pytest collection (including test-module imports) and guarded test execution, Python's socket audit hook denies connection, DNS, and datagram attempts by default and reports denials even when caught. HTTPX in-process transports, SQLite, and asyncio still work. A local IPv6 ephemeral bind is allowed for urllib3's capability check; it sends no traffic. Only explicitly selected Qdrant integration tests may open TCP connections to the configured IPv4 loopback port; collection never gets that exception.

This is not an OS sandbox. It does not cover pytest and plugin startup before the collection hook, including initial conftest imports, or native code and subprocesses that bypass the Python hook. Dependency installation occurs separately from the offline checks.

Keep the server on loopback. The API accepts Host values `127.0.0.1` and `localhost` and rejects nonlocal Origin values (allowed browser origins use HTTP port 8000). It does not enable CORS or expose financial mutations. The request-binding tests use a controlled in-process mutation; they do not satisfy the first-call, upload, or public-release security gates.

## Repository secret scanning

The [Secret scanning workflow](.github/workflows/secret-scanning.yml) uses the
official [Gitleaks v8.30.1 release](https://github.com/gitleaks/gitleaks/releases/tag/v8.30.1)
without an external scanning service or license. It scans Git history on every
pull request and push to `main`, including documentation-only changes. CI
fetches full history and fails on findings or scan errors. It logs finding
metadata, not secret values, and uploads no report.

To run the same history scan locally, install the verified release for your
platform and run this from the repository root in a full clone:

```sh
(
  set -e
  test "$(gitleaks version)" = "8.30.1"
  test "$(git rev-parse --is-shallow-repository)" = false
  test ! -e .gitleaksignore && test ! -L .gitleaksignore || exit 1
  scan_dir=$(mktemp -d)
  trap 'rm -rf -- "$scan_dir"' EXIT
  printf '[extend]\nuseDefault = true\n' > "$scan_dir/rules.toml"
  gitleaks git --config "$scan_dir/rules.toml" \
    --gitleaks-ignore-path "$scan_dir" --ignore-gitleaks-allow \
    --log-opts="--all --full-history --diff-merges=first-parent --no-ext-diff --no-textconv --text HEAD" \
    --redact=100 --no-banner --no-color --verbose --exit-code=42 .
)
```

This scans commits reachable from local refs and `HEAD`, not uncommitted files
or unfetched refs. Keep databases and logs, private keys including `*.pem`,
real environment files, uploads, reports and caches out of Git.
[The ignore rules](.gitignore) preserve environment templates and reviewed
project instructions while ignoring private Codex, Claude and Cursor state.
Ignore rules do not remove files that are already tracked.

If a scan flags a real credential, revoke or rotate it immediately and report
the file, commit and credential type privately without copying the value.
Deleting the file in a later commit does not revoke the credential or remove it
from older commits and copies. Follow the [incident response guidance](docs/SECURITY.md#10-incident-response)
before any history cleanup.

## License

Original RAG Forge project material is licensed under the [MIT License](LICENSE). Third-party documentation, corpus content, and other third-party materials remain subject to their respective licenses and are not covered by RAG Forge's MIT License.
