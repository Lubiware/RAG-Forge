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

Keep the server on loopback. The API accepts Host values `127.0.0.1` and `localhost` and rejects nonlocal Origin values (allowed browser origins use HTTP port 8000). It does not enable CORS or expose write endpoints. Request binding for sensitive mutations is deferred until such routes exist; this does not satisfy the first-call, upload, or public-release security gates.

## License

Original RAG Forge project material is licensed under the [MIT License](LICENSE). Third-party documentation, corpus content, and other third-party materials remain subject to their respective licenses and are not covered by RAG Forge's MIT License.
