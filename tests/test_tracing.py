"""Offline tests for execution tracing, token aggregation, redaction, and fail-soft I/O."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from agno.run.base import RunStatus
from agno.run.team import TeamRunOutput

from research_assistant.agents.coordinator import build_query_trace, extract_token_usage
from research_assistant.agents.general import GENERAL_AGENT_NAME
from research_assistant.agents.retriever import RETRIEVER_AGENT_NAME
from research_assistant.config import Settings
from research_assistant.logger import REDACTED_PLACEHOLDER, write_trace
from research_assistant.rag import DuckDBStore
from research_assistant.runner import ResearchAssistant
from research_assistant.schemas import (
    AssistantResponse,
    QueryTrace,
    RetrievedChunk,
    ToolCallSummary,
)
from research_assistant.ui import make_retrieved_context_hooks

DUMMY_API_KEY = "sk-or-v1-unit_test_dummy_key_00008"


class FakeEmbedder:
    embedding_dim = 384

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 384 for _ in texts]

    def embed_query(self, _query: str) -> list[float]:
        return [0.1] * 384


def _sample_chunk(content: str = "CONFIDENTIAL_BODY_TEXT_DO_NOT_LOG") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="c1",
        source_filename="annual_report.pdf",
        page_number=1,
        chunk_index=0,
        content=content,
        similarity_score=0.882,
    )


def test_write_trace_writes_metadata_only_jsonl_without_chunk_body(tmp_path: Path) -> None:
    secret_body = "CONFIDENTIAL_BODY_TEXT_DO_NOT_LOG"
    trace_path = tmp_path / "logs" / "traces.jsonl"
    response = AssistantResponse(
        query="What was FY2025 sales revenue?",
        answer="$120M",
        query_mode="hybrid",
        agents_invoked=[RETRIEVER_AGENT_NAME, GENERAL_AGENT_NAME],
        tools_called=[
            ToolCallSummary(
                tool_name="document_lookup",
                inputs={"query": "FY2025 sales revenue"},
                output_summary="found=True, 1 chunk(s)",
            )
        ],
        retrieved_chunks=[_sample_chunk(content=secret_body)],
        elapsed_ms=345.6,
        query_id="abc123def456",
        token_usage={"input_tokens": 120, "output_tokens": 45, "total_tokens": 165},
    )

    trace = build_query_trace(response, model_id="nvidia/nemotron-3-ultra-550b-a55b:free")
    write_trace(trace, trace_path)
    write_trace(trace, trace_path)

    raw_text = trace_path.read_text(encoding="utf-8")
    lines = [line for line in raw_text.splitlines() if line.strip()]
    assert len(lines) == 2
    assert secret_body not in raw_text

    parsed = QueryTrace.model_validate(json.loads(lines[0]))
    assert parsed.query_id == "abc123def456"
    assert parsed.agents_invoked == [RETRIEVER_AGENT_NAME, GENERAL_AGENT_NAME]
    assert parsed.token_usage == {"input_tokens": 120, "output_tokens": 45, "total_tokens": 165}
    assert parsed.retrieved_chunks[0].source_filename == "annual_report.pdf"
    assert parsed.retrieved_chunks[0].page_number == 1


def test_write_trace_redacts_explicit_secrets_and_openrouter_keys(tmp_path: Path) -> None:
    explicit_secret = "my-internal-password-999"
    leaked_key = "sk-or-v1-leaked_fake_token_xyz"
    trace_path = tmp_path / "traces.jsonl"
    trace = QueryTrace(
        query_id="q-secret",
        timestamp="2026-12-31T00:00:00+00:00",
        query_preview=f"check {explicit_secret} and {leaked_key}",
        query_mode="error",
        tools_called=[
            ToolCallSummary(
                tool_name="web_search",
                inputs={"query": explicit_secret},
                output_summary=f"error using {leaked_key}",
                error=f"failed with {explicit_secret}",
            )
        ],
        model_id="test-model",
        elapsed_ms=10.0,
        error=f"401 for {leaked_key}",
    )

    write_trace(trace, trace_path, secrets=[explicit_secret])

    content = trace_path.read_text(encoding="utf-8")
    assert explicit_secret not in content
    assert leaked_key not in content
    assert content.count(REDACTED_PLACEHOLDER) >= 4


def test_extract_token_usage_sums_leader_and_member_metrics() -> None:
    team_output = SimpleNamespace(
        metrics=SimpleNamespace(input_tokens=100, output_tokens=20, total_tokens=120),
        member_responses=[
            SimpleNamespace(
                metrics=SimpleNamespace(input_tokens=200, output_tokens=50, total_tokens=0)
            ),
            SimpleNamespace(
                metrics=SimpleNamespace(input_tokens=150, output_tokens=30, total_tokens=180)
            ),
        ],
    )

    usage = extract_token_usage(team_output)
    assert usage == {"input_tokens": 450, "output_tokens": 100, "total_tokens": 550}

    empty_output = SimpleNamespace(
        metrics=None,
        member_responses=[SimpleNamespace(metrics=None)],
    )
    assert extract_token_usage(empty_output) is None


def test_runner_ask_traces_when_enabled_skips_when_disabled_and_is_fail_soft(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace_path = tmp_path / "runner_traces.jsonl"
    fake_output = SimpleNamespace(
        status=RunStatus.completed,
        content="Answer text.",
        member_responses=[
            SimpleNamespace(
                agent_name=GENERAL_AGENT_NAME,
                tools=[],
                metrics=SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15),
            )
        ],
        metrics=SimpleNamespace(input_tokens=20, output_tokens=10, total_tokens=30),
    )

    class FakeTeam:
        def run(self, _query: str) -> object:
            return fake_output

    with DuckDBStore(":memory:") as store:
        enabled_settings = Settings(
            _env_file=None,
            openrouter_api_key=DUMMY_API_KEY,
            enable_tracing=True,
            trace_log_path=trace_path,
        )
        assistant = ResearchAssistant(
            settings=enabled_settings,
            store=store,
            embedder=FakeEmbedder(),
        )
        assistant._team = FakeTeam()
        assistant._team_manifest = ()

        response = assistant.ask("What is Python?")
        assert response.query_id is not None
        assert response.token_usage == {"input_tokens": 30, "output_tokens": 15, "total_tokens": 45}
        assert trace_path.exists()
        assert len(trace_path.read_text(encoding="utf-8").splitlines()) == 1

        # Fail-soft when write_trace raises OSError.
        def broken_write(*_args: object, **_kwargs: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr("research_assistant.runner.write_trace", broken_write)
        resilient = assistant.ask("Still works?")
        assert resilient.query_mode == "general"

        # Disabled tracing writes no new file.
        disabled_trace_path = tmp_path / "disabled_traces.jsonl"
        disabled_settings = Settings(
            _env_file=None,
            openrouter_api_key=DUMMY_API_KEY,
            enable_tracing=False,
            trace_log_path=disabled_trace_path,
        )
        disabled_assistant = ResearchAssistant(
            settings=disabled_settings,
            store=store,
            embedder=FakeEmbedder(),
        )
        disabled_assistant._team = FakeTeam()
        disabled_assistant._team_manifest = ()
        disabled_assistant.ask("No trace please")
        assert not disabled_trace_path.exists()


def test_ui_hooks_emit_trace_when_enabled(tmp_path: Path) -> None:
    trace_path = tmp_path / "ui_traces.jsonl"
    settings = Settings(
        _env_file=None,
        openrouter_api_key=DUMMY_API_KEY,
        enable_tracing=True,
        trace_log_path=trace_path,
    )
    collector = [_sample_chunk(content="UI_SECRET_CHUNK_BODY")]
    pre_hook, post_hook = make_retrieved_context_hooks(collector, settings=settings)

    pre_hook(SimpleNamespace(input_content="FY2025 revenue"))
    collector.append(_sample_chunk(content="UI_SECRET_CHUNK_BODY"))
    run_output = TeamRunOutput(content="Revenue was $120M.", status=RunStatus.completed)
    post_hook(run_output)

    raw_text = trace_path.read_text(encoding="utf-8")
    assert "UI_SECRET_CHUNK_BODY" not in raw_text
    parsed = QueryTrace.model_validate(json.loads(raw_text.strip()))
    assert parsed.model_id == settings.llm_model_id
    assert parsed.retrieved_chunks[0].source_filename == "annual_report.pdf"
