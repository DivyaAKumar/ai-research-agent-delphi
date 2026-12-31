"""Offline unit tests for paragraph-aware recursive chunking."""

import pytest

from research_assistant.rag.chunker import chunk_document
from research_assistant.rag.loader import LoadedDocument, LoadedPage


def _make_doc(pages: list[LoadedPage], filename: str = "doc.md") -> LoadedDocument:
    return LoadedDocument(
        source_filename=filename,
        content_hash="abcdef1234567890" * 4,
        file_size_bytes=500,
        pages=pages,
    )


def test_short_document_emits_single_chunk_without_duplication() -> None:
    doc = _make_doc([LoadedPage(page_number=None, text="Short single paragraph.")])

    chunks = chunk_document(doc, chunk_size=200, chunk_overlap=40)

    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].content == "Short single paragraph."
    assert chunks[0].page_number is None


def test_markdown_paragraphs_pack_up_to_chunk_size() -> None:
    text = (
        "# Section One\n\n"
        "First short paragraph about policy rules.\n\n"
        "## Section Two\n\n"
        "Second paragraph covering refund timelines in detail.\n\n"
        "Third paragraph explaining backup purge schedules."
    )
    doc = _make_doc([LoadedPage(page_number=None, text=text)])

    chunks = chunk_document(doc, chunk_size=110, chunk_overlap=20)

    assert len(chunks) >= 2
    assert all(len(chunk.content) <= 110 for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_oversized_single_paragraph_splits_within_bounds() -> None:
    long_sentence = "Enterprise analytics revenue grew consistently across all regions. "
    paragraph = (long_sentence * 40).strip()
    assert len(paragraph) > 2500
    doc = _make_doc([LoadedPage(page_number=None, text=paragraph)])

    chunks = chunk_document(doc, chunk_size=300, chunk_overlap=50)

    assert len(chunks) > 8
    assert all(len(chunk.content) <= 300 for chunk in chunks)


def test_adjacent_chunks_share_word_aligned_overlap() -> None:
    words = [f"token{i:03d}" for i in range(60)]
    text = " ".join(words)
    doc = _make_doc([LoadedPage(page_number=None, text=text)])

    chunks = chunk_document(doc, chunk_size=120, chunk_overlap=30)

    assert len(chunks) >= 3
    for prev_chunk, next_chunk in zip(chunks, chunks[1:], strict=False):
        prev_words = prev_chunk.content.split()
        next_words = next_chunk.content.split()
        overlap_words = set(prev_words[-5:]) & set(next_words[:5])
        assert overlap_words, "Expected shared complete words across adjacent chunk boundary."


def test_multipage_pdf_keeps_page_numbers_strictly_separate() -> None:
    doc = _make_doc(
        [
            LoadedPage(page_number=1, text="Page one financial summary. " * 10),
            LoadedPage(page_number=2, text="Page two outlook projections. " * 10),
        ],
        filename="annual_report.pdf",
    )

    chunks = chunk_document(doc, chunk_size=150, chunk_overlap=25)

    assert any(chunk.page_number == 1 for chunk in chunks)
    assert any(chunk.page_number == 2 for chunk in chunks)
    for chunk in chunks:
        if chunk.page_number == 1:
            assert "Page two" not in chunk.content
        else:
            assert "Page one" not in chunk.content
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


@pytest.mark.parametrize(("chunk_size", "chunk_overlap"), [(0, 0), (100, -1), (100, 100), (80, 90)])
def test_invalid_chunk_parameters_raise_value_error(chunk_size: int, chunk_overlap: int) -> None:
    doc = _make_doc([LoadedPage(page_number=None, text="Some content.")])

    with pytest.raises(ValueError):
        chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
