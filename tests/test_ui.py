"""Offline tests for the Agno AgentOS UI layer (zero LLM calls)."""

import ast
from pathlib import Path
from types import SimpleNamespace

from agno.run.team import TeamRunOutput
from fastapi.testclient import TestClient

from research_assistant.agents import (
    COORDINATOR_NAME,
    GENERAL_AGENT_NAME,
    RETRIEVER_AGENT_NAME,
)
from research_assistant.config import Settings
from research_assistant.rag import DuckDBStore
from research_assistant.runner import ResearchAssistant
from research_assistant.schemas import RetrievedChunk
from research_assistant.ui import (
    EMPTY_CONTEXT_NOTE,
    EXECUTION_SUMMARY_MARKER,
    RETRIEVED_CONTEXT_HEADER,
    create_app,
    make_retrieved_context_hooks,
)

DUMMY_API_KEY = "sk-or-v1-unit_test_dummy_key_00007"
UI_MODULE_PATH = Path("src/research_assistant/ui.py")


class FakeEmbedder:
    """Lightweight embedder placeholder so offline UI tests never load ONNX weights."""

    embedding_dim = 384

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 384 for _ in texts]

    def embed_query(self, _query: str) -> list[float]:
        return [0.1] * 384


def _sample_chunk(
    chunk_id: str = "c1",
    page_number: int | None = 1,
    content: str = "FY2025 sales revenue reached $120,000,000.",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        source_filename="annual_report.pdf",
        page_number=page_number,
        chunk_index=0,
        content=content,
        similarity_score=0.8882,
    )


def test_ui_module_has_no_storage_or_embedder_imports() -> None:
    tree = ast.parse(UI_MODULE_PATH.read_text(encoding="utf-8"))
    forbidden_prefixes = ("duckdb", "fastembed", "research_assistant.rag")
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)

    for module_name in imported:
        assert not module_name.startswith(forbidden_prefixes), (
            f"ui.py must not import '{module_name}' directly."
        )


def test_create_app_serves_health_config_and_registers_coordinator_team(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        openrouter_api_key=DUMMY_API_KEY,
        session_db_path=tmp_path / "sessions.db",
    )
    with DuckDBStore(":memory:") as store:
        assistant = ResearchAssistant(
            settings=settings,
            store=store,
            embedder=FakeEmbedder(),
        )
        app = create_app(settings=settings, assistant=assistant)

        with TestClient(app) as client:
            health = client.get("/health")
            config = client.get("/config")
            teams = client.get("/teams")

    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert config.status_code == 200
    assert config.json()["os_id"] == "ai-research-assistant"
    assert teams.status_code == 200
    team_names = [team["name"] for team in teams.json()]
    assert COORDINATOR_NAME in team_names


def test_agent_os_sessions_endpoint_returns_200_with_sqlite_db(tmp_path: Path) -> None:
    session_db_path = tmp_path / "sessions.db"
    settings = Settings(
        _env_file=None,
        openrouter_api_key=DUMMY_API_KEY,
        session_db_path=session_db_path,
    )
    with DuckDBStore(":memory:") as store:
        assistant = ResearchAssistant(
            settings=settings,
            store=store,
            embedder=FakeEmbedder(),
        )
        app = create_app(settings=settings, assistant=assistant)

        with TestClient(app) as client:
            sessions = client.get("/sessions")
            team_sessions = client.get("/sessions?type=team")

    assert sessions.status_code == 200
    assert "data" in sessions.json()
    assert team_sessions.status_code == 200
    assert "data" in team_sessions.json()
    assert session_db_path.exists()


def test_ui_post_hook_renders_execution_summary_and_retrieved_context() -> None:
    long_content = "FY2025   sales\n\nrevenue reached $120,000,000. " + (
        "Additional audited breakdown details for the fiscal year. " * 6
    )
    collector: list[RetrievedChunk] = [
        _sample_chunk("c1", page_number=1, content=long_content),
        _sample_chunk("c1", page_number=1, content=long_content),
    ]
    pre_hook, post_hook = make_retrieved_context_hooks(collector)

    # Turn 1: Hybrid run deduplicates tool names and collapses truncated chunks in <details>.
    lookup_tool_exec = SimpleNamespace(
        tool_name="document_lookup",
        tool_args={"query": "FY2025 sales revenue"},
        result='{"query":"FY2025 sales revenue","chunks":[{}],"found":true}',
        tool_call_error=False,
    )
    hybrid_output = TeamRunOutput(
        content="FY2025 revenue was $120M (+15% = $138M).",
        member_responses=[
            SimpleNamespace(
                agent_name=RETRIEVER_AGENT_NAME,
                tools=[lookup_tool_exec, lookup_tool_exec],
            ),
            SimpleNamespace(
                agent_name=GENERAL_AGENT_NAME,
                tools=[
                    SimpleNamespace(
                        tool_name="calculate",
                        tool_args={"expression": "120 * 1.15"},
                        result='{"expression":"120 * 1.15","result":138.0,"error":null}',
                        tool_call_error=False,
                    )
                ],
            ),
        ],
    )
    post_hook(hybrid_output)
    post_hook(hybrid_output)

    assert hybrid_output.content.count(EXECUTION_SUMMARY_MARKER) == 1
    assert "Mode: `hybrid`" in hybrid_output.content
    assert f"Handled by: {RETRIEVER_AGENT_NAME}, {GENERAL_AGENT_NAME}" in hybrid_output.content
    assert "Tools: document_lookup, calculate" in hybrid_output.content
    assert "document_lookup, document_lookup" not in hybrid_output.content
    assert "<details>" in hybrid_output.content
    assert "<summary>Retrieved Context (1 chunk — annual_report.pdf)</summary>" in (
        hybrid_output.content
    )
    assert "</details>" in hybrid_output.content
    assert "1. `annual_report.pdf` (page 1, score `0.8882`): " in hybrid_output.content
    assert "FY2025 sales revenue reached $120,000,000." in hybrid_output.content
    assert "...`" in hybrid_output.content

    # Turn 2: pre-hook clears stale chunks; General run shows summary and explicit empty context.
    pre_hook()
    assert collector == []
    general_output = TeamRunOutput(
        content="A hash table maps keys to values.",
        member_responses=[SimpleNamespace(agent_name=GENERAL_AGENT_NAME, tools=[])],
    )
    post_hook(general_output)

    assert EXECUTION_SUMMARY_MARKER in general_output.content
    assert "Mode: `general`" in general_output.content
    assert f"Handled by: {GENERAL_AGENT_NAME}" in general_output.content
    assert "Tools: None" in general_output.content
    assert EMPTY_CONTEXT_NOTE in general_output.content
    assert "<details>" not in general_output.content
    assert RETRIEVED_CONTEXT_HEADER not in general_output.content
