"""Document ingestion, chunking, embedding, and DuckDB storage (Module 3)."""

from research_assistant.rag.chunker import TextChunk, build_document_id, chunk_document
from research_assistant.rag.embedder import LocalEmbedder
from research_assistant.rag.loader import (
    SUPPORTED_EXTENSIONS,
    LoadedDocument,
    LoadedPage,
    is_supported_filename,
    load_document,
    load_url,
)
from research_assistant.rag.pipeline import (
    IngestionResult,
    ingest_directory,
    ingest_file,
    ingest_url,
    retrieve,
)
from research_assistant.rag.store import DuckDBStore

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "DuckDBStore",
    "IngestionResult",
    "LoadedDocument",
    "LoadedPage",
    "LocalEmbedder",
    "TextChunk",
    "build_document_id",
    "chunk_document",
    "ingest_directory",
    "ingest_file",
    "ingest_url",
    "is_supported_filename",
    "load_document",
    "load_url",
    "retrieve",
]
