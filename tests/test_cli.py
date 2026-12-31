"""Offline unit tests for the Module 6 stdlib argparse CLI and response formatter."""

from pathlib import Path

import pytest

from research_assistant.cli import format_response, main
from research_assistant.schemas import AssistantResponse, RetrievedChunk, ToolCallSummary

DUMMY_API_KEY = "sk-or-v1-unit_test_dummy_key_00006"


class FakeEmbedder:
    """Lightweight deterministic embedder for fast offline CLI tests."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 384 for _ in texts]

    def embed_query(self, _query: str) -> list[float]:
        return [0.1] * 384


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="c1",
        source_filename="annual_report.pdf",
        page_number=1,
        chunk_index=0,
        content="FY2025 sales revenue reached $120,000,000.",
        similarity_score=0.8882,
    )


def test_format_response_for_general_query_shows_rag_skipped() -> None:
    response = AssistantResponse(
        query="What is a hash table?",
        answer="A hash table maps keys to values in average O(1) time.",
        query_mode="general",
        agents_invoked=["General Agent"],
        tools_called=[],
        retrieved_chunks=[],
        elapsed_ms=250.5,
    )

    formatted = format_response(response)

    assert "=== Final Answer ===" in formatted
    assert "Mode: general" in formatted
    assert "Agents Invoked: General Agent" in formatted
    assert "Tools Called: None" in formatted
    assert "None (RAG was not invoked / no matching document chunks)." in formatted


def test_format_response_for_rag_and_hybrid_displays_tools_and_chunks() -> None:
    response = AssistantResponse(
        query="Revenue + 15%",
        answer="FY2025 revenue was $120M; +15% is $138M.",
        query_mode="hybrid",
        agents_invoked=["Retriever Agent", "General Agent"],
        tools_called=[
            ToolCallSummary(
                tool_name="document_lookup",
                inputs={"query": "FY2025 revenue"},
                output_summary="found=True, 1 chunk(s)",
            ),
            ToolCallSummary(
                tool_name="calculate",
                inputs={"expression": "120000000 * 1.15"},
                output_summary="result=138000000.0",
            ),
        ],
        retrieved_chunks=[_sample_chunk()],
        elapsed_ms=1420.2,
    )

    formatted = format_response(response)

    assert "Mode: hybrid" in formatted
    assert "Retriever Agent, General Agent" in formatted
    assert "document_lookup" in formatted
    assert "calculate" in formatted
    assert "[1] annual_report.pdf (page 1) | score: 0.8882" in formatted
    assert "FY2025 sales revenue reached $120,000,000." in formatted


def test_cli_ingest_and_docs_subcommands_offline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", DUMMY_API_KEY)
    db_path = tmp_path / "cli_test.duckdb"
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "notes.txt").write_text("CLI ingestion smoke test notes.", encoding="utf-8")

    assert main(["--db", str(db_path), "docs"], embedder=FakeEmbedder()) == 0
    assert "No documents indexed yet." in capsys.readouterr().out

    assert main(["--db", str(db_path), "ingest", str(docs_dir)], embedder=FakeEmbedder()) == 0
    ingest_out = capsys.readouterr().out
    assert "notes.txt: inserted" in ingest_out

    assert main(["--db", str(db_path), "docs"], embedder=FakeEmbedder()) == 0
    docs_out = capsys.readouterr().out
    assert "notes.txt" in docs_out
    assert "chunks=1" in docs_out
