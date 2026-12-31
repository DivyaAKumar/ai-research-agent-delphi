"""Paragraph-aware recursive text chunking with page preservation and word-aligned overlap."""

import re
from dataclasses import dataclass

from research_assistant.rag.loader import LoadedDocument

_HEADING_OR_PARAGRAPH_SPLIT = re.compile(r"\n\n+|\n(?=#+\s)")
_NEWLINE_SPLIT = re.compile(r"\n")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_SPACE_SPLIT = re.compile(r" ")


@dataclass(frozen=True)
class TextChunk:
    """A single chunk ready to be embedded and persisted in DuckDB."""

    chunk_id: str
    source_filename: str
    page_number: int | None
    chunk_index: int
    content: str


def build_document_id(source_filename: str, content_hash: str) -> str:
    """Build a deterministic document identifier from filename and SHA-256 prefix."""
    return f"{source_filename}::{content_hash[:12]}"


def _validate_chunk_settings(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})."
        )


def _split_hard(text: str, chunk_size: int) -> list[str]:
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def _split_with_separators(
    text: str,
    chunk_size: int,
    separators: list[tuple[re.Pattern[str], str]],
) -> list[tuple[str, str]]:
    """Recursively split oversized text into `(join_separator, unit)` pairs <= `chunk_size`."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [("", cleaned)]
    if not separators:
        return [("", part) for part in _split_hard(cleaned, chunk_size)]

    pattern, join_sep = separators[0]
    parts = [part.strip() for part in pattern.split(cleaned) if part.strip()]
    if len(parts) <= 1:
        return _split_with_separators(cleaned, chunk_size, separators[1:])

    units: list[tuple[str, str]] = []
    for index, part in enumerate(parts):
        prefix_sep = "" if index == 0 else join_sep
        if len(part) <= chunk_size:
            units.append((prefix_sep, part))
        else:
            sub_units = _split_with_separators(part, chunk_size, separators[1:])
            if sub_units:
                first_sep, first_text = sub_units[0]
                units.append((prefix_sep if index > 0 else first_sep, first_text))
                units.extend(sub_units[1:])
    return units


def _extract_word_aligned_tail(text: str, max_overlap: int) -> str:
    """Return up to `max_overlap` trailing characters without starting mid-word."""
    if max_overlap <= 0 or not text:
        return ""
    if len(text) <= max_overlap:
        return text

    start = len(text) - max_overlap
    # If cutting inside a word, advance past the partial word to the next whitespace boundary.
    if not text[start - 1].isspace() and not text[start].isspace():
        next_space = text.find(" ", start)
        if next_space == -1:
            next_newline = text.find("\n", start)
            if next_newline == -1:
                return ""
            start = next_newline + 1
        else:
            start = next_space + 1

    return text[start:].strip()


def _pack_units(
    units: list[tuple[str, str]],
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    chunks: list[str] = []
    current = ""

    for sep, unit in units:
        if not current:
            current = unit
            continue

        joiner = sep if sep else "\n\n"
        candidate = f"{current}{joiner}{unit}"
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        chunks.append(current)
        # Keep overlap strictly bounded so `overlap + sep + unit` always fits in `chunk_size`.
        overlap_sep = " "
        max_allowed_overlap = min(chunk_overlap, chunk_size - len(overlap_sep) - len(unit))
        tail = _extract_word_aligned_tail(current, max_allowed_overlap)
        current = f"{tail}{overlap_sep}{unit}" if tail else unit

    if current:
        chunks.append(current)
    return chunks


def _split_page_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    separators = [
        (_HEADING_OR_PARAGRAPH_SPLIT, "\n\n"),
        (_NEWLINE_SPLIT, "\n"),
        (_SENTENCE_SPLIT, " "),
        (_SPACE_SPLIT, " "),
    ]
    units = _split_with_separators(cleaned, chunk_size, separators)
    return _pack_units(units, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def chunk_document(
    loaded_doc: LoadedDocument,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> list[TextChunk]:
    """Split a loaded document into page-bounded chunks with sequential IDs."""
    _validate_chunk_settings(chunk_size, chunk_overlap)
    document_id = build_document_id(loaded_doc.source_filename, loaded_doc.content_hash)

    chunks: list[TextChunk] = []
    chunk_index = 0
    for page in loaded_doc.pages:
        page_chunks = _split_page_text(
            page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        for content in page_chunks:
            chunks.append(
                TextChunk(
                    chunk_id=f"{document_id}::chunk-{chunk_index}",
                    source_filename=loaded_doc.source_filename,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    content=content,
                )
            )
            chunk_index += 1

    return chunks
