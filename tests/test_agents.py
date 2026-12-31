"""Offline isolation tests and opt-in live standalone tests for Module 5 specialist agents."""

import ast
import time
from pathlib import Path

import pytest
from agno.models.openrouter import OpenRouter
from agno.run.base import RunStatus
from pydantic import ValidationError

from research_assistant.agents import (
    GENERAL_AGENT_NAME,
    GENERAL_AGENT_ROLE,
    GENERAL_INSTRUCTIONS,
    RETRIEVER_AGENT_NAME,
    RETRIEVER_AGENT_ROLE,
    RETRIEVER_INSTRUCTIONS,
    build_general_agent,
    build_retriever_agent,
)
from research_assistant.config import Settings, load_settings
from research_assistant.llm import get_llm
from research_assistant.rag import DuckDBStore, LocalEmbedder, ingest_directory, retrieve
from research_assistant.schemas import RetrievedChunk
from research_assistant.tools import make_document_lookup_tool

DUMMY_API_KEY = "sk-or-v1-unit_test_dummy_key_00005"
SAMPLE_DOCS_DIR = Path("data/sample_docs")
AGENTS_DIR = Path("src/research_assistant/agents")


def _dummy_model() -> OpenRouter:
    return OpenRouter(id="nvidia/nemotron-3-ultra-550b-a55b:free", api_key=DUMMY_API_KEY)


def _registered_tool_names(tools: list[object] | None) -> set[str]:
    names: set[str] = set()
    for tool in tools or []:
        name = getattr(tool, "name", None) or getattr(tool, "__name__", "")
        names.add(str(name))
    return names


def _executed_tool_names(tools: list[object] | None) -> list[str]:
    return [str(getattr(tool, "tool_name", "")) for tool in (tools or [])]


def _imported_module_names(file_path: Path) -> set[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def _load_live_settings() -> Settings:
    try:
        return load_settings()
    except ValidationError as exc:
        pytest.skip(f"Skipping live specialist test: no valid API key configured ({exc})")


@pytest.fixture(scope="module")
def sample_rag_store(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[DuckDBStore, LocalEmbedder]:
    db_path = tmp_path_factory.mktemp("agents_live") / "sample.duckdb"
    embedder = LocalEmbedder("BAAI/bge-small-en-v1.5")
    store = DuckDBStore(db_path, embedding_dim=embedder.embedding_dim)
    results = ingest_directory(SAMPLE_DOCS_DIR, store=store, embedder=embedder)
    assert all(item.status == "inserted" for item in results)
    yield store, embedder
    store.close()


# --- Offline unit tests ---


def test_retriever_agent_owns_only_document_lookup_tool() -> None:
    lookup_tool = make_document_lookup_tool(lambda _query, _top_k: [])
    agent = build_retriever_agent(model=_dummy_model(), lookup_tool=lookup_tool)

    tool_names = _registered_tool_names(agent.tools)

    assert agent.name == RETRIEVER_AGENT_NAME
    assert agent.role == RETRIEVER_AGENT_ROLE
    assert agent.tool_call_limit == 3
    assert tool_names == {"document_lookup"}
    assert "calculate" not in tool_names
    assert "web_search" not in tool_names


def test_general_agent_owns_only_calculator_and_web_search_tools() -> None:
    agent = build_general_agent(model=_dummy_model())

    tool_names = _registered_tool_names(agent.tools)

    assert agent.name == GENERAL_AGENT_NAME
    assert agent.role == GENERAL_AGENT_ROLE
    assert agent.tool_call_limit == 4
    assert tool_names == {"calculate", "web_search"}
    assert "document_lookup" not in tool_names


def test_agents_include_anti_hallucination_and_untrusted_data_instructions() -> None:
    retriever_text = " ".join(RETRIEVER_INSTRUCTIONS).lower()
    general_text = " ".join(GENERAL_INSTRUCTIONS).lower()

    for text in (retriever_text, general_text):
        assert "i don't know" in text
        assert "untrusted" in text
        assert "hallucinat" in text


def test_agent_modules_do_not_import_storage_or_embedder() -> None:
    forbidden_prefixes = ("duckdb", "fastembed", "research_assistant.rag")

    for py_file in (
        AGENTS_DIR / "__init__.py",
        AGENTS_DIR / "retriever.py",
        AGENTS_DIR / "general.py",
    ):
        imports = _imported_module_names(py_file)
        for imported in imports:
            assert not imported.startswith(forbidden_prefixes), (
                f"{py_file.name} must not import '{imported}'."
            )

    retriever_imports = _imported_module_names(AGENTS_DIR / "retriever.py")
    assert all("calculator" not in name and "web_search" not in name for name in retriever_imports)

    general_imports = _imported_module_names(AGENTS_DIR / "general.py")
    assert all("document_lookup" not in name for name in general_imports)


# --- Opt-in live standalone specialist tests ---


@pytest.mark.live
def test_live_retriever_agent_grounded_rag_answer(
    sample_rag_store: tuple[DuckDBStore, LocalEmbedder],
) -> None:
    settings = _load_live_settings()
    store, embedder = sample_rag_store
    collected: list[RetrievedChunk] = []
    lookup_tool = make_document_lookup_tool(
        lambda q, k: retrieve(
            q, store=store, embedder=embedder, top_k=k, min_score=settings.min_similarity_score
        ),
        chunk_collector=collected,
    )
    agent = build_retriever_agent(model=get_llm(settings), lookup_tool=lookup_tool)

    response = agent.run("What was Delphi Analytics' FY2025 sales revenue?")
    time.sleep(2.0)

    assert response is not None
    assert response.status == RunStatus.completed, f"Run failed: {response.content}"
    assert "document_lookup" in _executed_tool_names(response.tools)
    assert any(c.source_filename == "annual_report.pdf" and c.page_number == 1 for c in collected)
    assert "120" in str(response.content)


@pytest.mark.live
def test_live_retriever_agent_unanswerable_question_says_i_dont_know(
    sample_rag_store: tuple[DuckDBStore, LocalEmbedder],
) -> None:
    settings = _load_live_settings()
    store, embedder = sample_rag_store
    collected: list[RetrievedChunk] = []
    lookup_tool = make_document_lookup_tool(
        lambda q, k: retrieve(
            q, store=store, embedder=embedder, top_k=k, min_score=settings.min_similarity_score
        ),
        chunk_collector=collected,
    )
    agent = build_retriever_agent(model=get_llm(settings), lookup_tool=lookup_tool)

    response = agent.run("What is the company's dental insurance reimbursement limit?")
    time.sleep(2.0)

    content_lower = str(response.content).lower()
    assert response is not None
    assert response.status == RunStatus.completed, f"Run failed: {response.content}"
    assert "document_lookup" in _executed_tool_names(response.tools)
    assert collected == []
    assert any(
        phrase in content_lower for phrase in ("i don't know", "don't know", "do not contain")
    )
    assert "$" not in str(response.content)


@pytest.mark.live
def test_live_general_agent_direct_knowledge_without_tools() -> None:
    settings = _load_live_settings()
    agent = build_general_agent(model=get_llm(settings))

    response = agent.run(
        "In one sentence, what is the difference between a list and a tuple in Python?"
    )
    time.sleep(2.0)

    assert response is not None
    assert response.status == RunStatus.completed, f"Run failed: {response.content}"
    assert isinstance(response.content, str) and response.content.strip() != ""
    assert _executed_tool_names(response.tools) == []


@pytest.mark.live
def test_live_general_agent_uses_calculator_tool() -> None:
    settings = _load_live_settings()
    agent = build_general_agent(model=get_llm(settings))

    response = agent.run("Calculate 120000000 * 1.15 using the calculator tool.")
    time.sleep(2.0)

    assert response is not None
    assert response.status == RunStatus.completed, f"Run failed: {response.content}"
    assert "calculate" in _executed_tool_names(response.tools)
    assert "138" in str(response.content).replace(",", "")


@pytest.mark.live
def test_live_general_agent_uses_web_search_tool() -> None:
    settings = _load_live_settings()
    agent = build_general_agent(model=get_llm(settings))

    response = agent.run("Search the web for competitor FY2025 annual revenue comparisons.")

    content_lower = str(response.content).lower()
    assert response is not None
    assert response.status == RunStatus.completed, f"Run failed: {response.content}"
    assert "web_search" in _executed_tool_names(response.tools)
    assert any(
        token in content_lower for token in ("novadata", "stratos", "meridian", "example.com")
    )
