# RAG Forge

**Build. Evaluate. Observe. Optimize.**

RAG Forge is an open-source, domain-agnostic platform for engineering, evaluating, observing, and optimizing retrieval-augmented generation (RAG) systems.

**Status: Active development.** A minimal local API is available; the RAG capabilities below are planned.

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

From the repository root, with uv installed:

```sh
cd backend
uv sync --locked
uv --offline run --locked uvicorn rag_forge.api:create_app --factory --host 127.0.0.1 --port 8000 --no-proxy-headers
```

The local API serves `/health`, `/ready`, `/openapi.json`, and interactive docs at `/docs`. Health is independent of readiness. Readiness is currently ready by default because no dependency checks are registered; an unavailable, failed, or timed-out check returns HTTP 503 without diagnostic details.

Set `RAG_FORGE_READINESS_TIMEOUT_SECONDS` to adjust the shared readiness deadline (default `1.0`; greater than zero and at most five seconds). Invalid values prevent startup. The API version comes from the installed package metadata. This API needs no credentials, services, or runtime storage.

Keep the server on loopback. The API accepts Host values `127.0.0.1` and `localhost` and rejects nonlocal Origin values (allowed browser origins use HTTP port 8000). It does not enable CORS or expose write endpoints. Request binding for sensitive mutations is deferred until such routes exist; this does not satisfy the first-call, upload, or public-release security gates.

## License

Original RAG Forge project material is licensed under the [MIT License](LICENSE). Third-party documentation, corpus content, and other third-party materials remain subject to their respective licenses and are not covered by RAG Forge's MIT License.
