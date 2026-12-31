"""Offline unit tests and live integration tests for the Module 6 Coordinator Team."""

import ast
import re
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from agno.models.openrouter import OpenRouter
from agno.run.base import RunStatus
from agno.team import TeamMode
from pydantic import ValidationError

from research_assistant.agents import (
    COORDINATOR_NAME,
    GENERAL_AGENT_NAME,
    RETRIEVER_AGENT_NAME,
    build_coordinator,
    build_general_agent,
    build_retriever_agent,
    run_query,
)
from research_assistant.config import Settings, load_settings
from research_assistant.llm import get_llm
from research_assistant.rag import DuckDBStore, LocalEmbedder, ingest_directory, retrieve
from research_assistant.schemas import RetrievedChunk
from research_assistant.tools import make_document_lookup_tool

DUMMY_API_KEY = "sk-or-v1-unit_test_dummy_key_00006"
SAMPLE_DOCS_DIR = Path("data/sample_docs")
COORDINATOR_PATH = Path("src/research_assistant/agents/coordinator.py")


def _dummy_model() -> OpenRouter:
    return OpenRouter(id="nvidia/nemotron-3-ultra-550b-a55b:free", api_key=DUMMY_API_KEY)


def _sample_chunk(
    chunk_id: str = "chunk-1", content: str = "FY2025 revenue $120M"
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        source_filename="annual_report.pdf",
        page_number=1,
        chunk_index=0,
        content=content,
        similarity_score=0.88,
    )


def _load_live_settings() -> Settings:
    try:
        return load_settings()
    except ValidationError as exc:
        pytest.skip(f"Skipping live coordinator test: no valid API key configured ({exc})")


@pytest.fixture(scope="module")
def sample_rag_store(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[DuckDBStore, LocalEmbedder]:
    db_path = tmp_path_factory.mktemp("coordinator_live") / "sample.duckdb"
    embedder = LocalEmbedder("BAAI/bge-small-en-v1.5")
    store = DuckDBStore(db_path, embedding_dim=embedder.embedding_dim)
    results = ingest_directory(SAMPLE_DOCS_DIR, store=store, embedder=embedder)
    assert all(item.status == "inserted" for item in results)
    yield store, embedder
    store.close()


# --- Offline unit tests ---


def test_coordinator_owns_no_domain_tools_and_uses_coordinate_mode() -> None:
    model = _dummy_model()
    retriever = build_retriever_agent(model, make_document_lookup_tool(lambda _q, _k: []))
    general = build_general_agent(model)

    coordinator = build_coordinator(
        model=model,
        retriever_agent=retriever,
        general_agent=general,
        ingested_filenames=["annual_report.pdf", "company_policy.md"],
    )

    assert coordinator.name == COORDINATOR_NAME
    assert coordinator.mode == TeamMode.coordinate
    assert coordinator.share_member_interactions is True
    assert coordinator.tools is None
    assert [m.name for m in coordinator.members] == [RETRIEVER_AGENT_NAME, GENERAL_AGENT_NAME]


def test_coordinator_instructions_include_corpus_manifest_or_empty_message() -> None:
    model = _dummy_model()
    retriever = build_retriever_agent(model, make_document_lookup_tool(lambda _q, _k: []))
    general = build_general_agent(model)

    populated = build_coordinator(
        model=model,
        retriever_agent=retriever,
        general_agent=general,
        ingested_filenames=["annual_report.pdf", "company_policy.md"],
    )
    populated_text = " ".join(populated.instructions or [])
    assert "annual_report.pdf" in populated_text
    assert "company_policy.md" in populated_text

    empty = build_coordinator(
        model=model,
        retriever_agent=retriever,
        general_agent=general,
        ingested_filenames=[],
    )
    empty_text = " ".join(empty.instructions or [])
    assert "None (knowledge base is currently empty)" in empty_text


def test_coordinator_module_does_not_import_storage_or_embedder() -> None:
    tree = ast.parse(COORDINATOR_PATH.read_text(encoding="utf-8"))
    forbidden_prefixes = ("duckdb", "fastembed", "research_assistant.rag")
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)

    for module_name in imported:
        assert not module_name.startswith(forbidden_prefixes), (
            f"coordinator.py must not import '{module_name}'."
        )


@pytest.mark.parametrize("bad_query", ["", "   ", "x" * 4001])
def test_run_query_rejects_blank_or_oversized_queries_without_calling_team(bad_query: str) -> None:
    was_called = False

    class SpyTeam:
        def run(self, _query: str) -> object:
            nonlocal was_called
            was_called = True
            return None

    result = run_query(SpyTeam(), bad_query, [])

    assert was_called is False
    assert result.query_mode == "error"
    assert result.error is not None


def test_run_query_extracts_modes_metadata_clears_stale_chunks_and_deduplicates() -> None:
    stale_chunk = _sample_chunk(chunk_id="stale")
    fresh_chunk = _sample_chunk(chunk_id="fresh")
    collector = [stale_chunk]

    class FakeTeam:
        def __init__(self, member_responses: list[object], inject_chunks: list[RetrievedChunk]):
            self._member_responses = member_responses
            self._inject_chunks = inject_chunks

        def run(self, _query: str) -> object:
            collector.extend(self._inject_chunks)
            return SimpleNamespace(
                status=RunStatus.completed,
                content="Unified answer.",
                member_responses=self._member_responses,
            )

    calc_exec = SimpleNamespace(
        tool_name="calculate",
        tool_args={"expression": "2 + 2"},
        result='{"expression":"2 + 2","result":4.0,"error":null}',
        tool_call_error=False,
    )
    lookup_exec = SimpleNamespace(
        tool_name="document_lookup",
        tool_args={"query": "revenue"},
        result='{"query":"revenue","chunks":[{}],"found":true,"error":null}',
        tool_call_error=False,
    )

    general_only = FakeTeam(
        [SimpleNamespace(agent_name=GENERAL_AGENT_NAME, tools=[calc_exec])],
        inject_chunks=[],
    )
    res_general = run_query(general_only, "2 + 2", collector)
    assert res_general.query_mode == "general"
    assert res_general.agents_invoked == [GENERAL_AGENT_NAME]
    assert res_general.retrieved_chunks == []
    assert res_general.tools_called[0].output_summary == "result=4.0"

    rag_only = FakeTeam(
        [SimpleNamespace(agent_name=RETRIEVER_AGENT_NAME, tools=[lookup_exec])],
        inject_chunks=[fresh_chunk, fresh_chunk],
    )
    res_rag = run_query(rag_only, "revenue", collector)
    assert res_rag.query_mode == "rag"
    assert res_rag.agents_invoked == [RETRIEVER_AGENT_NAME]
    assert [c.chunk_id for c in res_rag.retrieved_chunks] == ["fresh"]

    hybrid = FakeTeam(
        [
            SimpleNamespace(agent_name=RETRIEVER_AGENT_NAME, tools=[lookup_exec]),
            SimpleNamespace(agent_name=GENERAL_AGENT_NAME, tools=[calc_exec]),
        ],
        inject_chunks=[fresh_chunk],
    )
    res_hybrid = run_query(hybrid, "revenue + 15%", collector)
    assert res_hybrid.query_mode == "hybrid"
    assert res_hybrid.agents_invoked == [RETRIEVER_AGENT_NAME, GENERAL_AGENT_NAME]
    assert [t.tool_name for t in res_hybrid.tools_called] == ["document_lookup", "calculate"]


def test_run_query_handles_exception_and_partial_tool_errors_cleanly() -> None:
    collector: list[RetrievedChunk] = []

    class ExplodingTeam:
        def run(self, _query: str) -> object:
            raise RuntimeError("Upstream timeout")

    err_res = run_query(ExplodingTeam(), "hello", collector)
    assert err_res.query_mode == "error"
    assert err_res.error == "Upstream timeout"

    chunk = _sample_chunk(chunk_id="ok-chunk")

    class PartialFailureTeam:
        def run(self, _query: str) -> object:
            collector.append(chunk)
            return SimpleNamespace(
                status=RunStatus.completed,
                content="Found revenue, but calculation failed.",
                member_responses=[
                    SimpleNamespace(agent_name=RETRIEVER_AGENT_NAME, tools=[]),
                    SimpleNamespace(
                        agent_name=GENERAL_AGENT_NAME,
                        tools=[
                            SimpleNamespace(
                                tool_name="calculate",
                                tool_args={"expression": "1/0"},
                                result=(
                                    '{"expression":"1/0","result":null,"error":"Division by zero."}'
                                ),
                                tool_call_error=False,
                            )
                        ],
                    ),
                ],
            )

    partial = run_query(PartialFailureTeam(), "divide by zero", collector)
    assert partial.query_mode == "hybrid"
    assert [c.chunk_id for c in partial.retrieved_chunks] == ["ok-chunk"]
    assert partial.tools_called[0].error == "Division by zero."


# --- Opt-in live integration tests ---


def _build_live_coordinator(
    settings: Settings,
    store: DuckDBStore,
    embedder: LocalEmbedder,
) -> tuple[object, list[RetrievedChunk], dict[str, int]]:
    collector: list[RetrievedChunk] = []
    spy = {"retrieve_calls": 0}

    def tracked_retrieve(query: str, top_k: int) -> list[RetrievedChunk]:
        spy["retrieve_calls"] += 1
        return retrieve(
            query,
            store=store,
            embedder=embedder,
            top_k=top_k,
            min_score=settings.min_similarity_score,
        )

    filenames = [doc["source_filename"] for doc in store.list_documents()]
    retriever = build_retriever_agent(
        model=get_llm(settings),
        lookup_tool=make_document_lookup_tool(tracked_retrieve, chunk_collector=collector),
    )
    general = build_general_agent(model=get_llm(settings))
    coordinator = build_coordinator(
        model=get_llm(settings),
        retriever_agent=retriever,
        general_agent=general,
        ingested_filenames=filenames,
    )
    return coordinator, collector, spy


@pytest.mark.live
def test_live_coordinator_general_query_skips_rag(
    sample_rag_store: tuple[DuckDBStore, LocalEmbedder],
) -> None:
    settings = _load_live_settings()
    store, embedder = sample_rag_store
    coordinator, collector, spy = _build_live_coordinator(settings, store, embedder)

    response = run_query(coordinator, "In one sentence, what is a hash table?", collector)
    time.sleep(2.5)

    assert response.query_mode == "general", f"Unexpected response: {response}"
    assert GENERAL_AGENT_NAME in response.agents_invoked
    assert RETRIEVER_AGENT_NAME not in response.agents_invoked
    assert spy["retrieve_calls"] == 0
    assert response.retrieved_chunks == []


@pytest.mark.live
def test_live_coordinator_calculator_query_skips_rag(
    sample_rag_store: tuple[DuckDBStore, LocalEmbedder],
) -> None:
    settings = _load_live_settings()
    store, embedder = sample_rag_store
    coordinator, collector, spy = _build_live_coordinator(settings, store, embedder)

    response = run_query(
        coordinator,
        "Calculate 15000 * (1.08 ** 5) using the calculator.",
        collector,
    )
    time.sleep(2.5)

    assert response.query_mode == "general", f"Unexpected response: {response}"
    assert spy["retrieve_calls"] == 0
    assert "calculate" in {t.tool_name for t in response.tools_called}
    assert response.retrieved_chunks == []
    assert "22039" in re.sub(r"[{},\s]", "", response.answer)


@pytest.mark.live
def test_live_coordinator_rag_query(
    sample_rag_store: tuple[DuckDBStore, LocalEmbedder],
) -> None:
    settings = _load_live_settings()
    store, embedder = sample_rag_store
    coordinator, collector, spy = _build_live_coordinator(settings, store, embedder)

    response = run_query(
        coordinator,
        "What was Delphi Analytics' FY2025 sales revenue in annual_report.pdf?",
        collector,
    )
    time.sleep(2.5)

    assert response.query_mode == "rag", f"Unexpected response: {response}"
    assert RETRIEVER_AGENT_NAME in response.agents_invoked
    assert "document_lookup" in {t.tool_name for t in response.tools_called}
    assert spy["retrieve_calls"] >= 1
    assert any(
        c.source_filename == "annual_report.pdf" and c.page_number == 1
        for c in response.retrieved_chunks
    )
    assert "120" in response.answer


@pytest.mark.live
def test_live_coordinator_unanswerable_rag_query(
    sample_rag_store: tuple[DuckDBStore, LocalEmbedder],
) -> None:
    settings = _load_live_settings()
    store, embedder = sample_rag_store
    coordinator, collector, _spy = _build_live_coordinator(settings, store, embedder)

    response = run_query(
        coordinator,
        "What is Delphi Analytics' dental insurance reimbursement limit "
        "according to the uploaded documents?",
        collector,
    )
    time.sleep(2.5)

    answer_lower = response.answer.lower()
    assert RETRIEVER_AGENT_NAME in response.agents_invoked
    assert all("dental" not in c.content.lower() for c in response.retrieved_chunks)
    assert any(
        phrase in answer_lower
        for phrase in ("i don't know", "don't know", "do not contain", "not contain")
    )
    assert "$" not in response.answer


@pytest.mark.live
def test_live_coordinator_hybrid_query(
    sample_rag_store: tuple[DuckDBStore, LocalEmbedder],
) -> None:
    settings = _load_live_settings()
    store, embedder = sample_rag_store
    coordinator, collector, _spy = _build_live_coordinator(settings, store, embedder)

    response = run_query(
        coordinator,
        "What is Delphi Analytics' FY2025 sales revenue in annual_report.pdf? "
        "Calculate what the revenue would be if it increased by 15%, and search the web "
        "to compare its revenue with other companies.",
        collector,
    )

    tool_names = {t.tool_name for t in response.tools_called}
    normalized_answer = re.sub(r"[{},\s]", "", response.answer)
    answer_lower = response.answer.lower()

    assert response.query_mode == "hybrid", f"Unexpected response: {response}"
    assert RETRIEVER_AGENT_NAME in response.agents_invoked
    assert GENERAL_AGENT_NAME in response.agents_invoked
    assert {"document_lookup", "calculate", "web_search"}.issubset(tool_names)
    assert any(
        c.source_filename == "annual_report.pdf" and c.page_number == 1
        for c in response.retrieved_chunks
    )
    assert "120" in normalized_answer
    assert "138" in normalized_answer
    assert any(comp in answer_lower for comp in ("novadata", "stratos", "meridian"))
