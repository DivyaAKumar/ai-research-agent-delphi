"""Document ingestion orchestration tying loader, chunker, embedder, and DuckDB storage."""

import socket
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from research_assistant.config import DEFAULT_MIN_SIMILARITY_SCORE
from research_assistant.logger import get_logger
from research_assistant.rag.chunker import chunk_document
from research_assistant.rag.embedder import LocalEmbedder
from research_assistant.rag.loader import (
    LoadedDocument,
    is_supported_filename,
    load_document,
    load_url,
)
from research_assistant.rag.store import DuckDBStore
from research_assistant.schemas import RetrievedChunk

IngestionStatus = Literal["inserted", "updated", "skipped", "failed"]
MAX_TOP_K = 10
DEFAULT_MAX_CONTEXT_CHARS = 6000

logger = get_logger(__name__)


@dataclass(frozen=True)
class IngestionResult:
    """Outcome summary for a single ingested file."""

    source_filename: str
    status: IngestionStatus
    chunk_count: int
    error: str | None = None


def _validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")


def _store_loaded_document(
    loaded: LoadedDocument,
    store: DuckDBStore,
    embedder: LocalEmbedder,
    chunk_size: int,
    chunk_overlap: int,
) -> IngestionResult:
    existing = store.get_document_by_filename(loaded.source_filename)
    if existing is not None and existing["content_hash"] == loaded.content_hash:
        logger.info(
            "Skipped unchanged document '%s' (%d chunks already stored).",
            loaded.source_filename,
            existing["chunk_count"],
        )
        return IngestionResult(
            source_filename=loaded.source_filename,
            status="skipped",
            chunk_count=int(existing["chunk_count"]),
        )

    chunks = chunk_document(loaded, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    embeddings = embedder.embed_texts([chunk.content for chunk in chunks])
    status = store.upsert_document(
        source_filename=loaded.source_filename,
        content_hash=loaded.content_hash,
        chunks=chunks,
        embeddings=embeddings,
    )
    logger.info(
        "Ingested '%s' with status=%s (%d chunks).", loaded.source_filename, status, len(chunks)
    )
    return IngestionResult(
        source_filename=loaded.source_filename,
        status=status,
        chunk_count=len(chunks),
    )


def ingest_file(
    file_path: Path | str,
    store: DuckDBStore,
    embedder: LocalEmbedder,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    allowed_root: Path | None = None,
) -> IngestionResult:
    """Ingest a single document into DuckDB, skipping unchanged files before embedding."""
    _validate_chunk_params(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    filename = Path(file_path).name

    try:
        loaded = load_document(file_path, allowed_root=allowed_root)
        return _store_loaded_document(
            loaded,
            store=store,
            embedder=embedder,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except (OSError, ValueError) as exc:
        logger.error("Failed to ingest '%s': %s", filename, exc)
        return IngestionResult(
            source_filename=filename,
            status="failed",
            chunk_count=0,
            error=str(exc),
        )


def ingest_url(
    url: str,
    store: DuckDBStore,
    embedder: LocalEmbedder,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    *,
    client: httpx.Client | None = None,
    resolver: Callable[..., list[Any]] = socket.getaddrinfo,
) -> IngestionResult:
    """Fetch a safe public URL and ingest extracted text into DuckDB."""
    _validate_chunk_params(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    label = (url.strip() if isinstance(url, str) else "")[:120] or "url"

    try:
        loaded = load_url(url, client=client, resolver=resolver)
        return _store_loaded_document(
            loaded,
            store=store,
            embedder=embedder,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except (OSError, ValueError) as exc:
        logger.error("Failed to ingest URL '%s': %s", label, exc)
        return IngestionResult(
            source_filename=label,
            status="failed",
            chunk_count=0,
            error=str(exc),
        )


def ingest_directory(
    directory: Path | str,
    store: DuckDBStore,
    embedder: LocalEmbedder,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> list[IngestionResult]:
    """Ingest all supported files inside a directory without letting one error stop the batch."""
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        raise ValueError(f"Ingestion directory does not exist or is not a directory: '{dir_path}'.")

    results: list[IngestionResult] = []
    for entry in sorted(dir_path.iterdir(), key=lambda path: path.name.lower()):
        if not entry.is_file():
            continue
        if not is_supported_filename(entry):
            logger.debug("Ignoring unsupported file '%s'.", entry.name)
            continue

        try:
            result = ingest_file(
                entry,
                store=store,
                embedder=embedder,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                allowed_root=dir_path,
            )
        except Exception as exc:
            logger.error("Unexpected error ingesting '%s': %s", entry.name, exc)
            result = IngestionResult(
                source_filename=entry.name,
                status="failed",
                chunk_count=0,
                error=str(exc),
            )
        results.append(result)

    return results


def _apply_context_budget(
    chunks: list[RetrievedChunk],
    max_context_chars: int,
) -> list[RetrievedChunk]:
    """Keep highest-scoring chunks within `max_context_chars` while always preserving top-1."""
    if not chunks:
        return []

    first = chunks[0]
    if len(first.content) > max_context_chars:
        return [first.model_copy(update={"content": first.content[:max_context_chars]})]

    selected: list[RetrievedChunk] = []
    used_chars = 0
    for chunk in chunks:
        if used_chars + len(chunk.content) > max_context_chars:
            break
        selected.append(chunk)
        used_chars += len(chunk.content)
    return selected


def retrieve(
    query: str,
    store: DuckDBStore,
    embedder: LocalEmbedder,
    top_k: int = 4,
    min_score: float = DEFAULT_MIN_SIMILARITY_SCORE,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> list[RetrievedChunk]:
    """Embed a query, run exact DuckDB cosine retrieval, and enforce context budget."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must not be empty.")
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValueError("top_k must be an integer.")
    if isinstance(max_context_chars, bool) or not isinstance(max_context_chars, int):
        raise ValueError("max_context_chars must be a positive integer.")
    if max_context_chars <= 0:
        raise ValueError("max_context_chars must be greater than zero.")

    cleaned_query = query.strip()
    effective_top_k = max(1, min(top_k, MAX_TOP_K))
    query_embedding = embedder.embed_query(cleaned_query)
    matches = store.search_similar(
        query_embedding,
        top_k=effective_top_k,
        min_score=min_score,
    )
    selected = _apply_context_budget(matches, max_context_chars=max_context_chars)

    if selected:
        sources = sorted({chunk.source_filename for chunk in selected})
        logger.info(
            "Retrieved %d chunk(s) (top_score=%.4f, sources=%s).",
            len(selected),
            selected[0].similarity_score,
            ", ".join(sources),
        )
    else:
        logger.info("Retrieved 0 chunks meeting min_score=%.2f.", min_score)

    return selected
