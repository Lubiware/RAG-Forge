"""Bounded UTF-8 extraction and character-based chunking."""

from dataclasses import dataclass

MAX_BYTES = 65_536
MAX_CHARACTERS = 32_768
MAX_CHUNKS = 128
MAX_CHUNK_SIZE = 4096
CHUNKING_VERSION = "lf-codepoints-v2"


class FixtureError(ValueError):
    """A fixture or requested scope is invalid for this ingestion path."""


@dataclass(frozen=True, slots=True)
class TextFixture:
    content: bytes
    source_id: str
    display_name: str
    media_type: str = "text/plain"


@dataclass(frozen=True, slots=True)
class Chunking:
    size: int = 512
    overlap: int = 64

    def __post_init__(self) -> None:
        if type(self.size) is not int or not 1 <= self.size <= MAX_CHUNK_SIZE:
            raise FixtureError("Invalid fixture chunk size")
        if type(self.overlap) is not int or not 0 <= self.overlap < self.size:
            raise FixtureError("Invalid fixture chunk overlap")


@dataclass(frozen=True, slots=True)
class Passage:
    start: int
    end: int
    text: str


def extract_text(fixture: TextFixture) -> str:
    if fixture.media_type != "text/plain":
        raise FixtureError("Only plain-text fixtures are supported")
    for value in (fixture.source_id, fixture.display_name):
        if len(value) > 256 or not value.strip() or not value.isprintable():
            raise FixtureError("Invalid fixture source metadata")
    if len(fixture.content) > MAX_BYTES:
        raise FixtureError("Fixture byte limit exceeded")
    try:
        text = fixture.content.decode("utf-8")
    except UnicodeDecodeError:
        raise FixtureError("Fixture is not valid UTF-8") from None
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if len(text) > MAX_CHARACTERS:
        raise FixtureError("Fixture text limit exceeded")
    if not text.strip() or any(c < " " and c not in "\t\n" for c in text):
        raise FixtureError("Fixture has no usable plain text")
    return text


def chunk_text(text: str, config: Chunking) -> tuple[Passage, ...]:
    """Use half-open offsets into the normalized Unicode text."""
    passages = []
    step = config.size - config.overlap
    for window, start in enumerate(range(0, len(text), step)):
        if window == MAX_CHUNKS:
            raise FixtureError("Fixture chunk limit exceeded")
        end = min(start + config.size, len(text))
        value = text[start:end]
        if value.strip():
            passages.append(Passage(start, end, value))
        if end == len(text):
            break
    return tuple(passages)
