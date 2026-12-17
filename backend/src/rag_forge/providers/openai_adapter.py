"""Trusted composition for explicitly prepared OpenAI fixture and query runs."""

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from uuid import UUID, uuid4

import httpx
from pydantic import SecretStr

from rag_forge.generation import format_request
from rag_forge.ingestion.models import FixtureRevision, IndexProfile, RevisionScope
from rag_forge.ingestion.service import FixtureIndex, FixtureIngestion
from rag_forge.ingestion.text import Chunking, TextFixture
from rag_forge.persistence.fixtures import FixtureStore
from rag_forge.providers.contracts import (
    GenerationRequest,
    GenerationResponse,
    ProviderError,
    Vector,
)
from rag_forge.providers.openai_payload import (
    EMBEDDING_MODEL,
    GENERATION_MODEL,
    AccountingMode,
    Prepared,
    prepare_embeddings,
    prepare_generation,
)
from rag_forge.providers.openai_transport import (
    FirstCallAuthorization,
    Value,
    _dispatch,
    check_environment,
)
from rag_forge.query import RAGQuery
from rag_forge.query_models import QueryRequest, QueryResult
from rag_forge.retrieval import RankedPassage, SemanticRetrieval
from rag_forge.spending.credentials import PaidConfiguration
from rag_forge.spending.execution import (
    AttemptContext,
    DispatchPermit,
    PaidExecutor,
    ProviderReply,
)
from rag_forge.spending.ledger import Ledger
from rag_forge.spending.models import ApprovalDisclosure, ApprovalTerms, Code, Denied


@dataclass(frozen=True, slots=True)
class QueryPlan:
    request: QueryRequest = field(repr=False)
    expected_evidence: tuple[RankedPassage, ...] = field(repr=False)
    terms: ApprovalTerms


@dataclass(frozen=True, slots=True)
class DocumentPlan:
    revision: FixtureRevision = field(repr=False)
    terms: ApprovalTerms


class _UnboundEmbedding:
    """Expose the index profile for staging without any usable provider."""

    model_id = EMBEDDING_MODEL

    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions

    async def embed_documents(self, texts: Sequence[str]) -> tuple[Vector, ...]:
        raise ProviderError("OpenAI execution requires an approved run")

    async def embed_query(self, text: str) -> Vector:
        raise ProviderError("OpenAI execution requires an approved run")


class _BoundEmbedding(_UnboundEmbedding):
    def __init__(
        self,
        integration: "OpenAIIntegration",
        terms: ApprovalTerms,
        approval_id: UUID,
        *,
        revision: FixtureRevision | None = None,
        bases: tuple[str, ...] = (),
    ) -> None:
        super().__init__(integration.dimensions)
        self._integration = integration
        self._terms = terms
        self._approval = approval_id
        self._revision = revision
        self._bases = bases

    async def embed_documents(self, texts: Sequence[str]) -> tuple[Vector, ...]:
        revision = self._revision
        if revision is None or tuple(texts) != tuple(
            c.passage.text for c in revision.chunks
        ):
            raise ProviderError("OpenAI document scope mismatch")
        prepared = await asyncio.to_thread(self._integration._document, revision)
        value = await self._integration._execute(prepared, self._terms, self._approval)
        if not isinstance(value, tuple):
            raise ProviderError("OpenAI document embedding failed")
        return value

    async def embed_query(self, text: str) -> Vector:
        prepared = await asyncio.to_thread(
            self._integration._query_embedding, self._bases, text
        )
        value = await self._integration._execute(prepared, self._terms, self._approval)
        if not isinstance(value, tuple):
            raise ProviderError("OpenAI query embedding failed")
        return value[0]


class _BoundGeneration:
    model_id = GENERATION_MODEL

    def __init__(
        self, integration: "OpenAIIntegration", plan: QueryPlan, approval_id: UUID
    ) -> None:
        self._integration = integration
        self._plan = plan
        self._approval = approval_id

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        plan = self._plan
        prepared = await asyncio.to_thread(self._integration._generation, plan, request)
        value = await self._integration._execute(prepared, plan.terms, self._approval)
        if not isinstance(value, GenerationResponse):
            raise ProviderError("OpenAI generation failed")
        return value


class OpenAIIntegration:
    """Service-only integration; there is no default HTTP transport or paid HTTP route."""

    def __init__(
        self,
        config: PaidConfiguration,
        ledger: Ledger,
        store: FixtureStore,
        index: FixtureIndex,
        *,
        dimensions: int,
        output_limit: int,
        transport_factory: Callable[[], httpx.MockTransport] | None = None,
        accounting: AccountingMode = AccountingMode.INTERCEPTED,
        first_call: FirstCallAuthorization | None = None,
    ) -> None:
        if type(dimensions) is not int or not 1 <= dimensions <= 1536:
            raise ProviderError("Unsupported OpenAI dimensions")
        if type(output_limit) is not int or not 1 <= output_limit <= 2048:
            raise ProviderError("Unsupported OpenAI output cap")
        if not isinstance(accounting, AccountingMode):
            raise ProviderError("Unsupported OpenAI accounting mode")
        self._ledger = ledger
        self._credential_configuration_id = config.identity
        self._executor = PaidExecutor(config, ledger, ())
        self._store = store
        self._index = index
        self._profile = IndexProfile(index.collection, EMBEDDING_MODEL, dimensions)
        self._output_limit = output_limit
        self._transport_factory = transport_factory
        self._accounting = accounting
        self._first_call = first_call

    @property
    def dimensions(self) -> int:
        return self._profile.dimensions

    def _today(self) -> date:
        return datetime.fromtimestamp(self._ledger.clock_ms() // 1000, UTC).date()

    def _document(self, revision: FixtureRevision) -> Prepared:
        check_environment()
        scope = self._store.require_staged(revision, self._profile)
        return prepare_embeddings(
            tuple(c.passage.text for c in revision.chunks),
            self.dimensions,
            (scope,),
            query=False,
            today=self._today(),
            accounting=self._accounting,
        )

    def _scope(self, bases: tuple[str, ...]) -> tuple[RevisionScope, ...]:
        if not 1 <= len(bases) <= 4 or len(set(bases)) != len(bases):
            raise ProviderError("Unsupported OpenAI query scope")
        return self._store.ready_scope(bases, self._profile)

    def _query_embedding(self, bases: tuple[str, ...], text: str) -> Prepared:
        check_environment()
        return prepare_embeddings(
            (text,),
            self.dimensions,
            self._scope(bases),
            query=True,
            today=self._today(),
            accounting=self._accounting,
        )

    def _generation(self, plan: QueryPlan, request: GenerationRequest) -> Prepared:
        check_environment()
        evidence = plan.expected_evidence
        if request != format_request(plan.request.question, evidence):
            raise ProviderError(
                "Actual evidence differs from the prepared OpenAI prompt"
            )
        scope = self._scope(plan.request.knowledge_base_ids)
        allowed = {(s.base_id, revision) for s in scope for revision in s.revisions}
        chunks = tuple(item.chunk for item in evidence)
        if (
            not chunks
            or any(
                (c.ref.knowledge_base_id, c.ref.revision_id) not in allowed
                for c in chunks
            )
            or self._store.eligible_chunks(tuple(c.ref for c in chunks)) != chunks
        ):
            raise ProviderError("OpenAI evidence is no longer eligible")
        return prepare_generation(
            request,
            self._output_limit,
            scope,
            self._today(),
            accounting=self._accounting,
        )

    async def stage_document(
        self,
        base_id: str,
        fixture: TextFixture,
        terms: ApprovalTerms,
        config: Chunking = Chunking(),
    ) -> DocumentPlan:
        service = FixtureIngestion(
            self._store, self._index, _UnboundEmbedding(self.dimensions)
        )
        return DocumentPlan(await service.stage(base_id, fixture, config), terms)

    def _prepare(self, plan: DocumentPlan | QueryPlan) -> tuple[Prepared, ...]:
        if isinstance(plan, DocumentPlan):
            return (self._document(plan.revision),)
        query = plan.request
        return (
            self._query_embedding(query.knowledge_base_ids, query.question),
            self._generation(
                plan, format_request(query.question, plan.expected_evidence)
            ),
        )

    def preview(self, plan: DocumentPlan | QueryPlan) -> ApprovalDisclosure:
        return self._executor.preview_prepared(
            plan.terms, tuple((p.disclosure, p.price) for p in self._prepare(plan))
        )

    def approve(self, plan: DocumentPlan | QueryPlan, *, acknowledged: str) -> UUID:
        return self._executor.approve_prepared(
            plan.terms,
            tuple((p.disclosure, p.price) for p in self._prepare(plan)),
            acknowledged=acknowledged,
        )

    async def _execute(
        self, prepared: Prepared, terms: ApprovalTerms, approval_id: UUID
    ) -> Value:
        context = AttemptContext(terms.request_id, approval_id, uuid4())
        if self._transport_factory is None and (
            self._first_call is None
            or not prepared.live_accounting
            or not self._first_call.allows(context, self._credential_configuration_id)
        ):
            raise ProviderError("OpenAI live transport is not authorized")

        async def send(
            credential: SecretStr, permit: DispatchPermit
        ) -> ProviderReply[Value]:
            return await _dispatch(
                prepared,
                credential,
                permit,
                self._transport_factory,
                first_call=self._first_call,
            )

        try:
            outcome, value = await self._executor.execute_prepared(
                context,
                prepared.disclosure,
                prepared.price,
                send,
            )
        except Denied:
            raise ProviderError("OpenAI operation denied") from None
        if outcome.code == Code.DEADLINE:
            raise TimeoutError("OpenAI deadline exceeded")
        if value is None:
            raise ProviderError(f"OpenAI operation failed: {outcome.code.value}")
        return value

    async def publish_document(
        self, plan: DocumentPlan, approval_id: UUID
    ) -> FixtureRevision:
        provider = _BoundEmbedding(
            self, plan.terms, approval_id, revision=plan.revision
        )
        service = FixtureIngestion(self._store, self._index, provider)
        return await service.complete_staged(plan.revision)

    async def query(self, plan: QueryPlan, approval_id: UUID) -> QueryResult:
        provider = _BoundEmbedding(
            self, plan.terms, approval_id, bases=plan.request.knowledge_base_ids
        )
        service = RAGQuery(
            SemanticRetrieval(self._store, self._index, provider),
            _BoundGeneration(self, plan, approval_id),
        )
        return await service.execute(plan.request, request_id=plan.terms.request_id)
