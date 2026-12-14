"""Application-owned deterministic query contracts."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

MAX_EVIDENCE = 5
BaseID = Annotated[
    str,
    StringConstraints(
        pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
    ),
]
ErrorCode = Literal[
    "execution_failed", "deadline_exceeded", "invalid_generation", "stale_evidence"
]


class QuerySettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    knowledge_base_ids: tuple[BaseID, ...] = Field(min_length=1, max_length=4)
    strategy: Literal["semantic"] = "semantic"
    top_k: int = Field(default=5, strict=True, ge=1, le=20)
    min_similarity: float = Field(
        default=0.5, strict=True, ge=-1, le=1, allow_inf_nan=False
    )
    context_chars: int = Field(default=6000, strict=True, ge=1, le=8000)

    @field_validator("knowledge_base_ids")
    @classmethod
    def distinct_bases(cls, bases: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(bases)) != len(bases):
            raise ValueError("Knowledge base IDs must be distinct")
        return bases


class QueryRequest(QuerySettings):
    question: str = Field(min_length=1, max_length=1024)

    @field_validator("question")
    @classmethod
    def nonblank_question(cls, question: str) -> str:
        if not question.strip():
            raise ValueError("A question is required")
        question.encode("utf-8")
        return question


class Evidence(BaseModel):
    model_config = ConfigDict(frozen=True)

    knowledge_base_id: str
    document_id: str
    revision_id: str
    chunk_id: str
    score: float
    ranking_stage: Literal["dense"] = "dense"
    score_type: Literal["cosine_similarity"] = "cosine_similarity"


class Citation(Evidence):
    source_id: str
    display_name: str
    start: int
    end: int
    passage: str


class QueryResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    request_id: str
    outcome: Literal["completed", "insufficient_evidence", "failed"]
    settings: QuerySettings
    grounding_status: Literal["not_performed"] = "not_performed"
    answer: str | None = None
    citations: tuple[Citation, ...] = ()
    evidence: tuple[Evidence, ...] = ()
    error: ErrorCode | None = None
