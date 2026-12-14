"""Shared fixture and index identities."""

from dataclasses import dataclass

from rag_forge.ingestion.text import Passage


@dataclass(frozen=True, slots=True)
class IndexProfile:
    collection: str
    model_id: str
    dimensions: int


@dataclass(frozen=True, slots=True)
class PointRef:
    chunk_id: str
    knowledge_base_id: str
    document_id: str
    revision_id: str

    def payload(self) -> dict[str, str]:
        return {
            "chunk_id": self.chunk_id,
            "knowledge_base_id": self.knowledge_base_id,
            "document_id": self.document_id,
            "revision_id": self.revision_id,
        }


@dataclass(frozen=True, slots=True)
class RankedPoint:
    ref: PointRef
    score: float


@dataclass(frozen=True, slots=True)
class RevisionScope:
    base_id: str
    revisions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FixtureChunk:
    ref: PointRef
    ordinal: int
    passage: Passage
    source_id: str
    display_name: str


@dataclass(frozen=True, slots=True)
class FixtureRevision:
    document_id: str
    revision_id: str
    chunks: tuple[FixtureChunk, ...]
    already_ready: bool
