"""Direct DuckDB persistence for ingested documents and `FLOAT[384]` chunk embeddings."""

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from research_assistant.config import DEFAULT_MIN_SIMILARITY_SCORE
from research_assistant.rag.chunker import TextChunk, build_document_id
from research_assistant.schemas import RetrievedChunk

DEFAULT_EMBEDDING_DIM = 384


class DuckDBStore:
    """Embedded DuckDB storage for document metadata and vector chunks."""

    def __init__(self, db_path: Path | str, embedding_dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int):
            raise ValueError("embedding_dim must be a positive integer.")
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be greater than zero.")

        self._db_path = str(db_path)
        self._embedding_dim = embedding_dim
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = duckdb.connect(self._db_path)
        self._initialize_tables()

    def _initialize_tables(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                document_id VARCHAR PRIMARY KEY,
                source_filename VARCHAR UNIQUE NOT NULL,
                content_hash VARCHAR NOT NULL,
                chunk_count INTEGER NOT NULL,
                ingested_at TIMESTAMP NOT NULL
            )
            """
        )
        self._conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id VARCHAR PRIMARY KEY,
                document_id VARCHAR NOT NULL,
                source_filename VARCHAR NOT NULL,
                chunk_index INTEGER NOT NULL,
                page_number INTEGER,
                content VARCHAR NOT NULL,
                embedding FLOAT[{self._embedding_dim}] NOT NULL
            )
            """
        )

    def _validate_embeddings(
        self,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> None:
        if not chunks:
            raise ValueError("Cannot upsert a document with zero chunks.")
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )

    def get_document_by_filename(self, source_filename: str) -> dict[str, Any] | None:
        """Fetch stored document metadata by exact filename, or `None` if absent."""
        row = self._conn.execute(
            """
            SELECT document_id, source_filename, content_hash, chunk_count, ingested_at
            FROM documents
            WHERE source_filename = ?
            """,
            [source_filename],
        ).fetchone()
        if row is None:
            return None
        return {
            "document_id": row[0],
            "source_filename": row[1],
            "content_hash": row[2],
            "chunk_count": row[3],
            "ingested_at": row[4],
        }

    def upsert_document(
        self,
        source_filename: str,
        content_hash: str,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> str:
        """Atomically insert, update, or skip a document based on its SHA-256 hash."""
        if not source_filename.strip() or not content_hash.strip():
            raise ValueError("source_filename and content_hash must not be empty.")
        self._validate_embeddings(chunks, embeddings)

        existing = self.get_document_by_filename(source_filename)
        if existing is not None and existing["content_hash"] == content_hash:
            return "skipped"

        status = "updated" if existing is not None else "inserted"
        document_id = build_document_id(source_filename, content_hash)
        ingested_at = datetime.now(UTC).replace(tzinfo=None)

        self._conn.execute("BEGIN TRANSACTION")
        try:
            if existing is not None:
                self._conn.execute(
                    "DELETE FROM chunks WHERE source_filename = ?",
                    [source_filename],
                )
                self._conn.execute(
                    "DELETE FROM documents WHERE source_filename = ?",
                    [source_filename],
                )

            self._conn.execute(
                """
                INSERT INTO documents (
                    document_id, source_filename, content_hash, chunk_count, ingested_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                [document_id, source_filename, content_hash, len(chunks), ingested_at],
            )

            for chunk, embedding in zip(chunks, embeddings, strict=True):
                if len(embedding) != self._embedding_dim:
                    raise ValueError(
                        f"Embedding dimension mismatch for '{chunk.chunk_id}': "
                        f"expected {self._embedding_dim}, got {len(embedding)}."
                    )
                self._conn.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id,
                        document_id,
                        source_filename,
                        chunk_index,
                        page_number,
                        content,
                        embedding
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        chunk.chunk_id,
                        document_id,
                        source_filename,
                        chunk.chunk_index,
                        chunk.page_number,
                        chunk.content,
                        embedding,
                    ],
                )

            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

        return status

    def list_documents(self) -> list[dict[str, Any]]:
        """List all stored document metadata records ordered by filename."""
        rows = self._conn.execute(
            """
            SELECT document_id, source_filename, content_hash, chunk_count, ingested_at
            FROM documents
            ORDER BY source_filename ASC
            """
        ).fetchall()
        return [
            {
                "document_id": row[0],
                "source_filename": row[1],
                "content_hash": row[2],
                "chunk_count": row[3],
                "ingested_at": row[4],
            }
            for row in rows
        ]

    def delete_document(self, source_filename: str) -> bool:
        """Atomically delete a document and all of its chunks. Returns `True` if deleted."""
        if self.get_document_by_filename(source_filename) is None:
            return False

        self._conn.execute("BEGIN TRANSACTION")
        try:
            self._conn.execute(
                "DELETE FROM chunks WHERE source_filename = ?",
                [source_filename],
            )
            self._conn.execute(
                "DELETE FROM documents WHERE source_filename = ?",
                [source_filename],
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        return True

    def count_chunks(self) -> int:
        """Return total number of stored chunk rows across all documents."""
        row = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return int(row[0]) if row is not None else 0

    def search_similar(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        min_score: float = DEFAULT_MIN_SIMILARITY_SCORE,
    ) -> list[RetrievedChunk]:
        """Return top-`k` chunks meeting `min_score` ranked by cosine similarity."""
        if len(query_embedding) != self._embedding_dim:
            raise ValueError(
                f"Query embedding dimension mismatch: expected {self._embedding_dim}, "
                f"got {len(query_embedding)}."
            )
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be an integer >= 1.")
        if (
            isinstance(min_score, bool)
            or not isinstance(min_score, (int, float))
            or math.isnan(min_score)
            or not (-1.0 <= float(min_score) <= 1.0)
        ):
            raise ValueError("min_score must be a number between -1.0 and 1.0.")

        rows = self._conn.execute(
            f"""
            WITH scored AS (
                SELECT
                    chunk_id,
                    source_filename,
                    page_number,
                    chunk_index,
                    content,
                    array_cosine_similarity(
                        embedding, CAST(? AS FLOAT[{self._embedding_dim}])
                    ) AS similarity_score
                FROM chunks
            )
            SELECT
                chunk_id,
                source_filename,
                page_number,
                chunk_index,
                content,
                similarity_score
            FROM scored
            WHERE similarity_score IS NOT NULL
              AND NOT isnan(similarity_score)
              AND similarity_score >= ?
            ORDER BY similarity_score DESC, source_filename ASC, chunk_index ASC
            LIMIT ?
            """,
            [query_embedding, float(min_score), top_k],
        ).fetchall()

        return [
            RetrievedChunk(
                chunk_id=row[0],
                source_filename=row[1],
                page_number=row[2],
                chunk_index=row[3],
                content=row[4],
                similarity_score=max(-1.0, min(1.0, float(row[5]))),
            )
            for row in rows
        ]

    def close(self) -> None:
        """Close the underlying DuckDB connection."""
        self._conn.close()

    def __enter__(self) -> "DuckDBStore":
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()
