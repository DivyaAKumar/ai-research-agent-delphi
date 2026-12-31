"""Offline unit tests for DuckDB document and vector chunk storage."""

from pathlib import Path

import pytest

from research_assistant.rag.chunker import TextChunk
from research_assistant.rag.store import DuckDBStore


def _dummy_vector(seed: float = 0.1, dim: int = 384) -> list[float]:
    return [seed] * dim


def _make_chunks(filename: str, doc_prefix: str, count: int) -> list[TextChunk]:
    return [
        TextChunk(
            chunk_id=f"{doc_prefix}::chunk-{i}",
            source_filename=filename,
            page_number=i + 1,
            chunk_index=i,
            content=f"Chunk {i} content for {filename}",
        )
        for i in range(count)
    ]


def test_upsert_insert_skip_update_and_delete(tmp_path: Path) -> None:
    db_path = tmp_path / "knowledge.duckdb"
    with DuckDBStore(db_path) as store:
        chunks_v1 = _make_chunks("policy.md", "p1", 2)
        vectors_v1 = [_dummy_vector(0.1), _dummy_vector(0.2)]

        assert store.upsert_document("policy.md", "hash_v1", chunks_v1, vectors_v1) == "inserted"
        assert store.count_chunks() == 2

        assert store.upsert_document("policy.md", "hash_v1", chunks_v1, vectors_v1) == "skipped"
        assert store.count_chunks() == 2

        chunks_v2 = _make_chunks("policy.md", "p2", 3)
        vectors_v2 = [_dummy_vector(0.3), _dummy_vector(0.4), _dummy_vector(0.5)]
        assert store.upsert_document("policy.md", "hash_v2", chunks_v2, vectors_v2) == "updated"
        assert store.count_chunks() == 3

        docs = store.list_documents()
        assert len(docs) == 1
        assert docs[0]["source_filename"] == "policy.md"
        assert docs[0]["content_hash"] == "hash_v2"
        assert docs[0]["chunk_count"] == 3

        assert store.delete_document("policy.md") is True
        assert store.delete_document("policy.md") is False
        assert store.count_chunks() == 0


def test_store_persists_across_close_and_reopen(tmp_path: Path) -> None:
    db_path = tmp_path / "persist.duckdb"
    chunks = _make_chunks("notes.txt", "n1", 2)
    vectors = [_dummy_vector(0.1), _dummy_vector(0.2)]

    store = DuckDBStore(db_path)
    store.upsert_document("notes.txt", "hash_notes", chunks, vectors)
    store.close()

    with DuckDBStore(db_path) as reopened:
        assert reopened.count_chunks() == 2
        doc = reopened.get_document_by_filename("notes.txt")
        assert doc is not None
        assert doc["content_hash"] == "hash_notes"


def test_upsert_rolls_back_atomically_on_bad_vector_dimension(tmp_path: Path) -> None:
    db_path = tmp_path / "rollback.duckdb"
    with DuckDBStore(db_path) as store:
        # Initial insert fails on second chunk vector -> zero partial rows remain.
        bad_chunks = _make_chunks("broken.txt", "b1", 2)
        bad_vectors = [_dummy_vector(0.1, dim=384), _dummy_vector(0.2, dim=10)]
        with pytest.raises(ValueError, match="dimension mismatch"):
            store.upsert_document("broken.txt", "bad_hash", bad_chunks, bad_vectors)

        assert store.get_document_by_filename("broken.txt") is None
        assert store.count_chunks() == 0

        # Valid initial doc followed by failing update -> original doc stays intact.
        good_chunks = _make_chunks("stable.txt", "s1", 2)
        good_vectors = [_dummy_vector(0.1), _dummy_vector(0.2)]
        assert store.upsert_document("stable.txt", "good_hash", good_chunks, good_vectors) == (
            "inserted"
        )

        with pytest.raises(ValueError, match="dimension mismatch"):
            store.upsert_document(
                "stable.txt",
                "new_bad_hash",
                _make_chunks("stable.txt", "s2", 2),
                bad_vectors,
            )

        doc = store.get_document_by_filename("stable.txt")
        assert doc is not None
        assert doc["content_hash"] == "good_hash"
        assert store.count_chunks() == 2


def test_parameterized_sql_handles_injection_style_filename(tmp_path: Path) -> None:
    evil_name = "report'; DROP TABLE chunks; --.txt"
    with DuckDBStore(tmp_path / "safe.duckdb") as store:
        chunks = _make_chunks(evil_name, "e1", 1)
        assert store.upsert_document(evil_name, "evil_hash", chunks, [_dummy_vector()]) == (
            "inserted"
        )
        assert store.get_document_by_filename(evil_name) is not None
        assert store.count_chunks() == 1
        assert store.delete_document(evil_name) is True
        assert store.count_chunks() == 0
