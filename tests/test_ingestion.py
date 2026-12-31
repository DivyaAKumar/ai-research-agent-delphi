"""Unit and local FastEmbed integration tests for the Module 3 ingestion pipeline."""

from pathlib import Path

from research_assistant.rag.embedder import EXPECTED_BGE_SMALL_DIM, LocalEmbedder
from research_assistant.rag.pipeline import ingest_directory, ingest_file
from research_assistant.rag.store import DuckDBStore

SAMPLE_DOCS_DIR = Path("data/sample_docs")


class FakeEmbedder:
    """Deterministic lightweight embedder for fast pipeline unit tests."""

    def __init__(self, dim: int = EXPECTED_BGE_SMALL_DIM) -> None:
        self.dim = dim
        self.call_count = 0

    @property
    def embedding_dim(self) -> int:
        return self.dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.call_count += 1
        return [[float(index + 1) * 0.01] * self.dim for index, _ in enumerate(texts)]


def test_ingest_file_skips_unchanged_before_embedding_and_updates_on_change(
    tmp_path: Path,
) -> None:
    doc_path = tmp_path / "notes.txt"
    doc_path.write_text("Initial version of project notes.", encoding="utf-8")
    embedder = FakeEmbedder()

    with DuckDBStore(tmp_path / "test.duckdb") as store:
        first = ingest_file(doc_path, store=store, embedder=embedder)
        second = ingest_file(doc_path, store=store, embedder=embedder)

        assert first.status == "inserted"
        assert second.status == "skipped"
        assert embedder.call_count == 1

        doc_path.write_text("Updated version of project notes with new details.", encoding="utf-8")
        third = ingest_file(doc_path, store=store, embedder=embedder)

        assert third.status == "updated"
        assert embedder.call_count == 2


def test_ingest_directory_isolates_corrupted_file_and_ignores_unsupported(
    tmp_path: Path,
) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "valid.txt").write_text("Clean text document.", encoding="utf-8")
    (docs_dir / "policy.md").write_text("# Policy\n\nValid policy details.", encoding="utf-8")
    (docs_dir / "corrupted.pdf").write_bytes(b"not a real pdf header")
    (docs_dir / "ignore.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    embedder = FakeEmbedder()
    with DuckDBStore(tmp_path / "batch.duckdb") as store:
        results = ingest_directory(docs_dir, store=store, embedder=embedder)

        status_by_name = {item.source_filename: item.status for item in results}
        assert status_by_name == {
            "corrupted.pdf": "failed",
            "policy.md": "inserted",
            "valid.txt": "inserted",
        }
        failed = next(item for item in results if item.source_filename == "corrupted.pdf")
        assert failed.error is not None
        assert len(store.list_documents()) == 2


def test_ingest_sample_docs_with_fastembed(tmp_path: Path) -> None:
    embedder = LocalEmbedder("BAAI/bge-small-en-v1.5")
    assert embedder.embedding_dim == 384

    with DuckDBStore(tmp_path / "sample.duckdb", embedding_dim=embedder.embedding_dim) as store:
        first_run = ingest_directory(SAMPLE_DOCS_DIR, store=store, embedder=embedder)

        assert len(first_run) == 3
        assert all(item.status == "inserted" for item in first_run)
        chunk_count = store.count_chunks()
        assert chunk_count >= 4
        assert len(store.list_documents()) == 3

        second_run = ingest_directory(SAMPLE_DOCS_DIR, store=store, embedder=embedder)
        assert all(item.status == "skipped" for item in second_run)
        assert store.count_chunks() == chunk_count
