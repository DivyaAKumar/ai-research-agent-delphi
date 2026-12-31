"""Offline unit and local FastEmbed integration tests for Module 4 retrieval."""

import math
from pathlib import Path

import pytest

from research_assistant.rag import (
    DuckDBStore,
    LocalEmbedder,
    TextChunk,
    ingest_directory,
    retrieve,
)
from research_assistant.rag.pipeline import MAX_TOP_K
from research_assistant.schemas import DocumentLookupOutput, RetrievedChunk
from research_assistant.tools import make_document_lookup_tool

SAMPLE_DOCS_DIR = Path("data/sample_docs")


def _basis_vector(dim: int, *entries: tuple[int, float]) -> list[float]:
    vec = [0.0] * dim
    for idx, val in entries:
        vec[idx] = val
    return vec


def _make_chunk(
    chunk_id: str,
    content: str,
    source_filename: str = "doc.txt",
    chunk_index: int = 0,
    page_number: int | None = None,
) -> TextChunk:
    return TextChunk(
        chunk_id=chunk_id,
        source_filename=source_filename,
        page_number=page_number,
        chunk_index=chunk_index,
        content=content,
    )


class FakeQueryEmbedder:
    """Deterministic embedder returning a preconfigured query vector."""

    def __init__(self, vector: list[float]) -> None:
        self._vector = vector

    def embed_query(self, _query: str) -> list[float]:
        return self._vector


@pytest.fixture(scope="module")
def sample_rag_store(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[DuckDBStore, LocalEmbedder]:
    db_path = tmp_path_factory.mktemp("rag_retrieval") / "sample.duckdb"
    embedder = LocalEmbedder("BAAI/bge-small-en-v1.5")
    store = DuckDBStore(db_path, embedding_dim=embedder.embedding_dim)
    results = ingest_directory(SAMPLE_DOCS_DIR, store=store, embedder=embedder)
    assert all(item.status == "inserted" for item in results)
    yield store, embedder
    store.close()


# --- Fast deterministic unit tests ---


def test_search_similar_ranks_by_cosine_similarity_and_ties() -> None:
    with DuckDBStore(":memory:", embedding_dim=4) as store:
        store.upsert_document(
            "a.txt",
            "h-a",
            [
                _make_chunk("c-low", "Low relevance", source_filename="a.txt", chunk_index=0),
                _make_chunk("c-high-a", "Tie A", source_filename="a.txt", chunk_index=1),
            ],
            [_basis_vector(4, (1, 1.0)), _basis_vector(4, (0, 1.0))],
        )
        store.upsert_document(
            "b.txt",
            "h-b",
            [_make_chunk("c-high-b", "Tie B", source_filename="b.txt", chunk_index=0)],
            [_basis_vector(4, (0, 1.0))],
        )
        store.upsert_document(
            "c.txt",
            "h-c",
            [_make_chunk("c-mid", "Mid relevance", source_filename="c.txt", chunk_index=0)],
            [_basis_vector(4, (0, 0.8), (1, 0.6))],
        )

        matches = store.search_similar(_basis_vector(4, (0, 1.0)), top_k=4, min_score=0.5)

        assert [m.chunk_id for m in matches] == ["c-high-a", "c-high-b", "c-mid"]
        assert matches[0].similarity_score == pytest.approx(1.0)
        assert matches[2].similarity_score == pytest.approx(0.8)


def test_search_similar_filters_min_score_and_empty_store() -> None:
    with DuckDBStore(":memory:", embedding_dim=4) as store:
        assert store.search_similar(_basis_vector(4, (0, 1.0)), top_k=3, min_score=0.5) == []

        store.upsert_document(
            "only.txt",
            "h1",
            [_make_chunk("c1", "Orthogonal")],
            [_basis_vector(4, (1, 1.0))],
        )
        assert store.search_similar(_basis_vector(4, (0, 1.0)), top_k=3, min_score=0.5) == []


def test_search_similar_excludes_nan_from_zero_norm_vectors() -> None:
    with DuckDBStore(":memory:", embedding_dim=4) as store:
        chunks = [
            _make_chunk("c-zero", "Zero vector", chunk_index=0),
            _make_chunk("c-valid", "Valid vector", chunk_index=1),
        ]
        vectors = [_basis_vector(4), _basis_vector(4, (0, 1.0))]
        store.upsert_document("vecs.txt", "h1", chunks, vectors)

        matches = store.search_similar(_basis_vector(4, (0, 1.0)), top_k=4, min_score=-1.0)
        assert [m.chunk_id for m in matches] == ["c-valid"]

        assert store.search_similar(_basis_vector(4), top_k=4, min_score=-1.0) == []


def test_search_similar_clamps_float32_rounding_safely() -> None:
    unit_val = 1.0 / math.sqrt(3.0)
    vec = [unit_val, unit_val, unit_val]
    with DuckDBStore(":memory:", embedding_dim=3) as store:
        store.upsert_document("unit.txt", "h1", [_make_chunk("c1", "Unit")], [vec])

        matches = store.search_similar(vec, top_k=1, min_score=0.99)

        assert len(matches) == 1
        assert -1.0 <= matches[0].similarity_score <= 1.0
        assert matches[0].similarity_score == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("query_vec", "top_k", "min_score"),
    [
        ([1.0, 0.0], 1, 0.5),
        ([1.0, 0.0, 0.0, 0.0], 0, 0.5),
        ([1.0, 0.0, 0.0, 0.0], True, 0.5),
        ([1.0, 0.0, 0.0, 0.0], 1, 1.5),
        ([1.0, 0.0, 0.0, 0.0], 1, float("nan")),
    ],
)
def test_search_similar_validates_arguments(
    query_vec: list[float],
    top_k: int,
    min_score: float,
) -> None:
    with DuckDBStore(":memory:", embedding_dim=4) as store:
        with pytest.raises(ValueError):
            store.search_similar(query_vec, top_k=top_k, min_score=min_score)


def test_retrieve_clamps_top_k_and_validates_inputs() -> None:
    with DuckDBStore(":memory:", embedding_dim=4) as store:
        chunks = [_make_chunk(f"c{i}", f"Chunk {i}", chunk_index=i) for i in range(15)]
        vectors = [_basis_vector(4, (0, 1.0)) for _ in range(15)]
        store.upsert_document("many.txt", "h1", chunks, vectors)
        embedder = FakeQueryEmbedder(_basis_vector(4, (0, 1.0)))

        results = retrieve("test query", store=store, embedder=embedder, top_k=500, min_score=0.5)
        assert len(results) == MAX_TOP_K

        with pytest.raises(ValueError, match="empty"):
            retrieve("   ", store=store, embedder=embedder)
        with pytest.raises(ValueError, match="greater than zero"):
            retrieve("test", store=store, embedder=embedder, max_context_chars=0)


def test_retrieve_enforces_context_char_budget() -> None:
    with DuckDBStore(":memory:", embedding_dim=4) as store:
        chunks = [
            _make_chunk("c0", "A" * 100, chunk_index=0),
            _make_chunk("c1", "B" * 100, chunk_index=1),
            _make_chunk("c2", "C" * 100, chunk_index=2),
        ]
        vectors = [
            _basis_vector(4, (0, 1.0)),
            _basis_vector(4, (0, 0.9), (1, 0.1)),
            _basis_vector(4, (0, 0.8), (1, 0.2)),
        ]
        store.upsert_document("budget.txt", "h1", chunks, vectors)
        embedder = FakeQueryEmbedder(_basis_vector(4, (0, 1.0)))

        limited = retrieve("query", store=store, embedder=embedder, top_k=3, max_context_chars=220)
        assert [c.chunk_id for c in limited] == ["c0", "c1"]

        truncated = retrieve("query", store=store, embedder=embedder, top_k=3, max_context_chars=40)
        assert len(truncated) == 1
        assert truncated[0].chunk_id == "c0"
        assert len(truncated[0].content) == 40


# --- Real local FastEmbed integration tests ---


def test_retrieve_sales_revenue_hits_annual_report_page_1(
    sample_rag_store: tuple[DuckDBStore, LocalEmbedder],
) -> None:
    store, embedder = sample_rag_store

    matches = retrieve(
        "What was Delphi Analytics' FY2025 sales revenue?",
        store=store,
        embedder=embedder,
    )

    assert len(matches) >= 1
    assert matches[0].source_filename == "annual_report.pdf"
    assert matches[0].page_number == 1
    assert "120,000,000" in matches[0].content or "120.0 million" in matches[0].content


def test_retrieve_policy_and_project_notes_queries(
    sample_rag_store: tuple[DuckDBStore, LocalEmbedder],
) -> None:
    store, embedder = sample_rag_store

    policy_matches = retrieve(
        "What is the refund window and data retention period?",
        store=store,
        embedder=embedder,
        top_k=2,
    )
    assert any(c.source_filename == "company_policy.md" for c in policy_matches)

    notes_matches = retrieve(
        "What retry backoff strategy is described in the project notes?",
        store=store,
        embedder=embedder,
        top_k=2,
    )
    assert any(c.source_filename == "project_notes.txt" for c in notes_matches)


@pytest.mark.parametrize(
    "unrelated_query",
    [
        "What is the company's dental insurance reimbursement limit?",
        "How do you bake a classic sourdough bread loaf?",
    ],
)
def test_retrieve_filters_out_unrelated_queries_with_default_threshold(
    sample_rag_store: tuple[DuckDBStore, LocalEmbedder],
    unrelated_query: str,
) -> None:
    store, embedder = sample_rag_store

    matches = retrieve(unrelated_query, store=store, embedder=embedder)

    assert matches == []


def test_document_lookup_tool_integration_with_retrieve(
    sample_rag_store: tuple[DuckDBStore, LocalEmbedder],
) -> None:
    store, embedder = sample_rag_store
    collected: list[RetrievedChunk] = []
    lookup_tool = make_document_lookup_tool(
        lambda q, k: retrieve(q, store=store, embedder=embedder, top_k=k),
        chunk_collector=collected,
    )

    hit_output = DocumentLookupOutput.model_validate_json(
        lookup_tool("What was Delphi Analytics' FY2025 sales revenue?", top_k=3)
    )
    assert hit_output.found is True
    assert hit_output.error is None
    assert hit_output.chunks[0].source_filename == "annual_report.pdf"
    assert len(collected) == len(hit_output.chunks)

    count_after_hit = len(collected)
    miss_output = DocumentLookupOutput.model_validate_json(
        lookup_tool("How do you bake a classic sourdough bread loaf?", top_k=3)
    )
    assert miss_output.found is False
    assert miss_output.chunks == []
    assert miss_output.error is None
    assert len(collected) == count_after_hit


def test_local_embedder_caches_repeated_queries_and_returns_fresh_copies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    class FakeVector:
        def __init__(self, values: list[float]) -> None:
            self._values = values

        def astype(self, _dtype: str) -> "FakeVector":
            return self

        def tolist(self) -> list[float]:
            return list(self._values)

    class FakeTextEmbedding:
        def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
            self.model_name = model_name
            self.cache_dir = cache_dir

        @staticmethod
        def get_embedding_size(_model_name: str) -> int:
            return 3

        def query_embed(self, query: str):
            calls.append(query)
            yield FakeVector([0.5, 0.25, float(len(calls))])

    monkeypatch.setattr("research_assistant.rag.embedder.TextEmbedding", FakeTextEmbedding)
    embedder = LocalEmbedder("fake/model")

    first = embedder.embed_query("FY2025 sales revenue")
    assert first == [0.5, 0.25, 1.0]
    first[0] = -999.0

    second = embedder.embed_query("  FY2025 sales revenue  ")
    assert second == [0.5, 0.25, 1.0]
    assert second is not first
    assert len(calls) == 1

    third = embedder.embed_query("Q4 operating expenses")
    assert third == [0.5, 0.25, 2.0]
    assert len(calls) == 2
