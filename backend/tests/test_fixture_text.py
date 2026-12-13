import pytest

from rag_forge.ingestion.text import (
    MAX_BYTES,
    MAX_CHARACTERS,
    MAX_CHUNKS,
    Chunking,
    FixtureError,
    Passage,
    TextFixture,
    chunk_text,
    extract_text,
)


def test_normalized_unicode_offsets_and_overlap_are_repeatable() -> None:
    fixture = TextFixture("A😀\r\nBC\rZ".encode(), "sample", "../../label.txt")
    text = extract_text(fixture)
    assert text == "A😀\nBC\nZ"
    config = Chunking(size=4, overlap=1)
    expected = (Passage(0, 4, "A😀\nB"), Passage(3, 7, "BC\nZ"))
    assert chunk_text(text, config) == chunk_text(text, config) == expected
    assert all(text[p.start : p.end] == p.text for p in expected)
    assert chunk_text("abcdef", Chunking(4, 1))[-1] == Passage(3, 6, "def")


@pytest.mark.parametrize(
    "fixture",
    [
        TextFixture(b"\xff", "source", "name"),
        TextFixture(b"", "source", "name"),
        TextFixture(b" \r\n\t", "source", "name"),
        TextFixture(b"x\x00", "source", "name"),
        TextFixture(b"valid", "source", "name", "text/html"),
        TextFixture(b"x" * (MAX_BYTES + 1), "source", "name"),
        TextFixture(b"x" * (MAX_CHARACTERS + 1), "source", "name"),
        TextFixture(b"valid", "\n", "name"),
    ],
)
def test_extract_rejects_invalid_fixtures(fixture: TextFixture) -> None:
    with pytest.raises(FixtureError):
        extract_text(fixture)


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (4097, 0), (4, -1), (4, 4)])
def test_reject_invalid_chunk_config(size: int, overlap: int) -> None:
    with pytest.raises(FixtureError):
        Chunking(size, overlap)


def test_chunk_count_limit() -> None:
    assert len(chunk_text("x" * 128, Chunking(1, 0))) == 128
    with pytest.raises(FixtureError, match="chunk limit"):
        chunk_text("x" * 129, Chunking(1, 0))


def test_blank_windows_keep_neighboring_text_and_original_offsets() -> None:
    text = " \t\n  A  \u2003     B   "
    expected = (Passage(4, 8, " A  "), Passage(12, 16, "  B "))

    assert chunk_text(text, Chunking(4, 0)) == expected
    assert all(
        text[passage.start : passage.end] == passage.text for passage in expected
    )


def test_blank_windows_count_toward_work_limit() -> None:
    config = Chunking(1, 0)
    assert chunk_text(" " * (MAX_CHUNKS - 1) + "x", config) == (
        Passage(MAX_CHUNKS - 1, MAX_CHUNKS, "x"),
    )
    with pytest.raises(FixtureError, match="chunk limit"):
        chunk_text(" " * MAX_CHUNKS + "x", config)
