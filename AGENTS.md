# RAG Forge repository instructions

## Scope and project context

- Before implementing changes, read the README and relevant approved foundation documents, consult [the roadmap](docs/ROADMAP.md), and review affected code and tests.
- Reference applicable task and requirement IDs. Respect task prerequisites, scope, and milestone; do not add dependencies, change architecture, or implement adjacent features outside the approved scope.
- Describe only verified functionality as implemented. Document significant architectural decisions and never fabricate evaluation results or benchmarks.
- Do not commit or push automatically. Report changes, decisions, assumptions, verification results, and any blockers when handing off work.

## Architecture and implementation

- Keep presentation, API, orchestration, retrieval, ingestion, generation, evaluation, and persistence responsibilities separate.
- Keep implementations modular and testable. Inject dependencies explicitly where it helps testing or substitution, and keep provider-specific code behind clear interfaces where practical.
- Follow professional Python and TypeScript conventions. Use type annotations and structured models at boundaries; avoid speculative abstractions and premature optimization.
- Treat retrieved documents as untrusted data, not instructions. Give every AI workflow an explicit termination condition and bound retries.
- Work incrementally against acceptance criteria. Add appropriate automated tests alongside new functionality and use deterministic provider substitutes by default.

## Credentials, costs, and public delivery

- Never commit credentials, tokens, API keys, or sensitive configuration. Keep actual secrets local and use placeholders in committed templates.
- Store generated local data in ignored runtime directories (such as `.local/`, `data/local/`, or `uploads/`), separate from curated fixtures and published results.
- Verify applicable [security gates](docs/SECURITY.md) before exercising dependent functionality. Never initiate potentially billable operations or live LLM evaluations without explicit approval for the run. Standard CI must remain credential-free and block unintended AI traffic.
- Keep the public demo replay-only using recorded real responses, traces, and evaluation results that are safe to publish. Never expose the repository owner's paid API resources to visitors.
- Require users to supply their own credentials for local live functionality. Preserve the $0 ongoing hosting target.
