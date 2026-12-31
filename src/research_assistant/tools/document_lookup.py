"""Typed wrapper around an injected document retrieval callable with chunk capture."""

import html
from collections.abc import Callable

from pydantic import ValidationError

from research_assistant.logger import get_logger
from research_assistant.schemas import (
    DocumentLookupInput,
    DocumentLookupOutput,
    RetrievedChunk,
)

RetrieveFn = Callable[[str, int], list[RetrievedChunk]]

logger = get_logger(__name__)


def lookup_documents(
    query: str,
    top_k: int,
    retrieve_fn: RetrieveFn,
    chunk_collector: list[RetrievedChunk] | None = None,
) -> DocumentLookupOutput:
    """Validate inputs, invoke `retrieve_fn`, optionally collect chunks, and handle errors."""
    try:
        validated = DocumentLookupInput(query=query, top_k=top_k)
    except ValidationError as exc:
        safe_query = query.strip() if isinstance(query, str) else str(query)
        return DocumentLookupOutput(
            query=safe_query,
            chunks=[],
            found=False,
            error=f"Invalid document lookup input: {exc.errors()[0]['msg']}",
        )

    try:
        chunks = retrieve_fn(validated.query, validated.top_k)
    except Exception as exc:
        logger.error("Document lookup failed for query=%r: %s", validated.query, exc)
        return DocumentLookupOutput(
            query=validated.query,
            chunks=[],
            found=False,
            error=f"Document lookup failed: {exc}",
        )

    if chunk_collector is not None and chunks:
        chunk_collector.extend(chunks)

    return DocumentLookupOutput(
        query=validated.query,
        chunks=chunks,
        found=bool(chunks),
        error=None,
    )


def make_document_lookup_tool(
    retrieve_fn: RetrieveFn,
    chunk_collector: list[RetrievedChunk] | None = None,
) -> Callable[[str, int], str]:
    """Build an Agno-ready `document_lookup` tool bound to `retrieve_fn` and collector."""

    def document_lookup(query: str, top_k: int = 4) -> str:
        """Search uploaded documents for relevant chunks and return `DocumentLookupOutput` JSON.

        When no relevant documents are found, returns `found=false` with an empty `chunks` list.
        """
        return lookup_documents(
            query=query,
            top_k=top_k,
            retrieve_fn=retrieve_fn,
            chunk_collector=chunk_collector,
        ).model_dump_json()

    return document_lookup


def format_chunks_for_prompt(chunks: list[RetrievedChunk]) -> str:
    """Wrap retrieved chunks in XML tags to separate untrusted document text from prompts."""
    if not chunks:
        return ""

    blocks: list[str] = []
    for chunk in chunks:
        source = html.escape(chunk.source_filename, quote=True)
        page = str(chunk.page_number) if chunk.page_number is not None else "N/A"
        safe_content = html.escape(chunk.content, quote=False)
        blocks.append(
            f'<retrieved_document source="{source}" page="{page}">\n'
            f"{safe_content}\n"
            "</retrieved_document>"
        )
    return "\n\n".join(blocks)
