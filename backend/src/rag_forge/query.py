"""One bounded deterministic retrieval-to-answer execution path."""

import asyncio
from uuid import UUID, uuid4

from rag_forge.generation import (
    AbstainedDraft,
    InvalidGeneration,
    evidence_json,
    generate_draft,
)
from rag_forge.providers.contracts import GenerationProvider
from rag_forge.query_models import (
    MAX_EVIDENCE,
    Citation,
    ErrorCode,
    Evidence,
    QueryRequest,
    QueryResult,
    QuerySettings,
)
from rag_forge.retrieval import QueryScopeError, RankedPassage, SemanticRetrieval

QUERY_TIMEOUT_SECONDS = 8.0


def select_evidence(
    candidates: tuple[RankedPassage, ...], settings: QuerySettings
) -> tuple[RankedPassage, ...]:
    chosen: tuple[RankedPassage, ...] = ()
    seen = set()
    for candidate in candidates:
        key = candidate.chunk.ref.chunk_id
        if key in seen or candidate.score < settings.min_similarity:
            continue
        tentative = (*chosen, candidate)
        if len(evidence_json(tentative)) > settings.context_chars:
            continue
        chosen = tentative
        seen.add(key)
        if len(chosen) == MAX_EVIDENCE:
            break
    return chosen


def _evidence(item: RankedPassage) -> Evidence:
    return Evidence(**item.chunk.ref.payload(), score=item.score)


def _citation(item: RankedPassage) -> Citation:
    chunk = item.chunk
    return Citation(
        **chunk.ref.payload(),
        score=item.score,
        source_id=chunk.source_id,
        display_name=chunk.display_name,
        start=chunk.passage.start,
        end=chunk.passage.end,
        passage=chunk.passage.text,
    )


class RAGQuery:
    def __init__(
        self, retrieval: SemanticRetrieval, generator: GenerationProvider
    ) -> None:
        self._retrieval = retrieval
        self._generator = generator

    async def execute(
        self, request: QueryRequest, *, request_id: UUID | None = None
    ) -> QueryResult:
        settings = QuerySettings.model_validate(
            request.model_dump(exclude={"question"})
        )
        reference = str(request_id or uuid4())
        error: ErrorCode
        try:
            async with asyncio.timeout(QUERY_TIMEOUT_SECONDS) as deadline:
                result = await self._execute(reference, request, settings)
            if deadline.expired():
                raise TimeoutError
            return result
        except QueryScopeError:
            raise
        except TimeoutError:
            error = "deadline_exceeded"
        except InvalidGeneration:
            error = "invalid_generation"
        except Exception:
            error = "execution_failed"
        return QueryResult(
            request_id=reference, outcome="failed", settings=settings, error=error
        )

    async def _execute(
        self, request_id: str, request: QueryRequest, settings: QuerySettings
    ) -> QueryResult:
        ranked = await self._retrieval.retrieve(
            settings.knowledge_base_ids, request.question, settings.top_k
        )
        selected = select_evidence(ranked, settings)
        evidence = tuple(_evidence(item) for item in selected)
        if not selected:
            return QueryResult(
                request_id=request_id,
                outcome="insufficient_evidence",
                settings=settings,
            )

        draft = await generate_draft(self._generator, request.question, selected)
        by_id = {item.chunk.ref.chunk_id: item for item in selected}
        if not isinstance(draft, AbstainedDraft) and any(
            key not in by_id for key in draft.citations
        ):
            raise InvalidGeneration("Citation was not supplied to generation")
        if not await self._retrieval.still_eligible(selected):
            return QueryResult(
                request_id=request_id,
                outcome="failed",
                settings=settings,
                error="stale_evidence",
            )
        if isinstance(draft, AbstainedDraft):
            return QueryResult(
                request_id=request_id,
                outcome="insufficient_evidence",
                settings=settings,
                evidence=evidence,
            )
        return QueryResult(
            request_id=request_id,
            outcome="completed",
            settings=settings,
            answer=draft.answer,
            citations=tuple(_citation(by_id[key]) for key in draft.citations),
            evidence=evidence,
        )
