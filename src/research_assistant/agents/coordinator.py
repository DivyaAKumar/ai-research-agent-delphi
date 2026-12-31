"""Coordinator Agent (Agno Team) orchestrating Retriever Agent and General Agent."""

import json
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from agno.agent import Agent
from agno.models.openrouter import OpenRouter
from agno.run.base import RunStatus
from agno.team import Team, TeamMode

from research_assistant.agents.general import GENERAL_AGENT_NAME
from research_assistant.agents.retriever import RETRIEVER_AGENT_NAME
from research_assistant.logger import get_logger, redact_text
from research_assistant.schemas import (
    AssistantResponse,
    QueryTrace,
    RetrievedChunk,
    ToolCallSummary,
    TraceChunkSummary,
)

COORDINATOR_NAME = "AI Research Assistant Coordinator"
COORDINATOR_ROLE = (
    "Coordinates Retriever Agent and General Agent to answer general, document, and hybrid "
    "research questions."
)
MAX_QUERY_LENGTH = 4000
MAX_QUERY_PREVIEW_LENGTH = 200
COORDINATOR_TOOL_CALL_LIMIT = 6

logger = get_logger(__name__)


def _new_query_id() -> str:
    return uuid4().hex[:12]


def _build_coordinator_instructions(ingested_filenames: Sequence[str]) -> list[str]:
    manifest = (
        ", ".join(ingested_filenames)
        if ingested_filenames
        else "None (knowledge base is currently empty)"
    )
    return [
        f"Available Uploaded Documents: {manifest}.",
        "1. General, math, or external web queries (not asking about uploaded documents or "
        f"internal company files): delegate ONLY to `{GENERAL_AGENT_NAME}`. Do NOT call "
        f"`{RETRIEVER_AGENT_NAME}`.",
        "2. Uploaded-document / RAG queries (referring to uploaded filenames or internal "
        f"company report/policy/notes info): delegate ONLY to `{RETRIEVER_AGENT_NAME}`.",
        "3. Hybrid queries requiring BOTH uploaded document facts AND calculation and/or web "
        "search:\n"
        f"   - Step 1: Delegate to `{RETRIEVER_AGENT_NAME}` FIRST to retrieve the exact facts "
        "or figures from the uploaded documents.\n"
        f"   - Step 2: Check whether `{RETRIEVER_AGENT_NAME}` found the figure. If found, "
        f"delegate to `{GENERAL_AGENT_NAME}` and explicitly include the exact retrieved figure "
        "and relevant context (such as fiscal year or industry) so it runs `calculate` and/or "
        "`web_search`.\n"
        "   - Step 3: Synthesize one clear, unified final answer citing both local document "
        "sources (filename + page number) and external web sources (title + URL).",
        "4. Strict anti-hallucination and partial-failure rule: Never invent facts, numbers, "
        f'or sources. If `{RETRIEVER_AGENT_NAME}` says "I don\'t know" or cannot find a needed '
        f"figure, do NOT pass a guessed number to `{GENERAL_AGENT_NAME}` for calculation — "
        'plainly state "I don\'t know" for the missing document part while still reporting any '
        "independent part that succeeded. Report tool errors honestly.",
        "5. Conflicting figures: If uploaded document numbers differ from web search results, "
        "present both clearly with their respective sources rather than silently picking one.",
        "6. Source transparency: Whenever document evidence is used, cite the exact "
        "`source_filename` (and `page_number` when available). Do not expose private internal "
        "reasoning or `<think>` tags.",
        "7. Charts and visualizations: Visual chart or image generation is not supported by this "
        "assistant. If a user asks for a chart, plot, or graph, state briefly that image/chart "
        "generation is not supported and provide a clean Markdown table instead.",
        "8. Follow-up references: When a user refers to 'the previous document', 'this pdf', or "
        "'the context provided', resolve it from the most recently referenced or uploaded file in "
        "the conversation history before asking for clarification.",
    ]


def build_coordinator(
    model: OpenRouter,
    retriever_agent: Agent,
    general_agent: Agent,
    ingested_filenames: Sequence[str] | Callable[[], Sequence[str]] = (),
    pre_hooks: Sequence[Callable[..., Any]] | None = None,
    post_hooks: Sequence[Callable[..., Any]] | None = None,
    db: Any = None,
) -> Team:
    """Build the Coordinator Agno `Team` with zero direct domain tools."""
    instructions: list[str] | Callable[[], list[str]]
    if callable(ingested_filenames):

        def _dynamic_instructions() -> list[str]:
            return _build_coordinator_instructions(ingested_filenames())

        instructions = _dynamic_instructions
    else:
        instructions = _build_coordinator_instructions(ingested_filenames)

    return Team(
        name=COORDINATOR_NAME,
        role=COORDINATOR_ROLE,
        mode=TeamMode.coordinate,
        model=model,
        members=[retriever_agent, general_agent],
        instructions=instructions,
        share_member_interactions=True,
        add_member_tools_to_context=True,
        store_member_responses=True,
        markdown=True,
        tool_call_limit=COORDINATOR_TOOL_CALL_LIMIT,
        pre_hooks=list(pre_hooks) if pre_hooks else None,
        post_hooks=list(post_hooks) if post_hooks else None,
        db=db,
    )


def _extract_agents_invoked(team_output: Any) -> list[str]:
    agents: list[str] = []
    seen: set[str] = set()
    for member_run in getattr(team_output, "member_responses", None) or []:
        name = getattr(member_run, "agent_name", None)
        if name and name not in seen:
            seen.add(name)
            agents.append(str(name))
    return agents


def _parse_json_object(raw_result: Any) -> dict[str, Any] | None:
    if not isinstance(raw_result, str):
        return None
    stripped = raw_result.strip()
    if not stripped.startswith("{"):
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _summarize_tool_execution(tool_exec: Any) -> ToolCallSummary:
    tool_name = str(getattr(tool_exec, "tool_name", "unknown"))
    raw_args = getattr(tool_exec, "tool_args", None)
    inputs = dict(raw_args) if isinstance(raw_args, dict) else {}
    raw_result = getattr(tool_exec, "result", None)
    tool_call_error = bool(getattr(tool_exec, "tool_call_error", False))

    parsed = _parse_json_object(raw_result)
    error_message: str | None = None
    if parsed is not None:
        if parsed.get("error"):
            error_message = str(parsed["error"])
            summary = f"error: {error_message}"
        elif "result" in parsed:
            summary = f"result={parsed['result']}"
        elif "chunks" in parsed and isinstance(parsed["chunks"], list):
            summary = f"found={parsed.get('found', False)}, {len(parsed['chunks'])} chunk(s)"
        elif "results" in parsed and isinstance(parsed["results"], list):
            summary = f"{len(parsed['results'])} result(s)"
        else:
            summary = str(raw_result)[:120]
    elif tool_call_error:
        error_message = str(raw_result or "Tool execution failed.")
        summary = f"error: {error_message}"
    elif raw_result is None:
        summary = "ok"
    else:
        summary = str(raw_result)[:120]

    return ToolCallSummary(
        tool_name=tool_name,
        inputs=inputs,
        output_summary=summary,
        error=error_message,
    )


def _extract_tools_called(team_output: Any) -> list[ToolCallSummary]:
    summaries: list[ToolCallSummary] = []
    for member_run in getattr(team_output, "member_responses", None) or []:
        for tool_exec in getattr(member_run, "tools", None) or []:
            summaries.append(_summarize_tool_execution(tool_exec))
    return summaries


def _deduplicate_chunks(chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
    unique: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id not in seen_ids:
            seen_ids.add(chunk.chunk_id)
            unique.append(chunk)
    return unique


def _determine_query_mode(
    agents_invoked: Sequence[str],
    has_retrieved_chunks: bool = False,
) -> Literal["general", "rag", "hybrid"]:
    has_retriever = RETRIEVER_AGENT_NAME in agents_invoked or has_retrieved_chunks
    has_general = GENERAL_AGENT_NAME in agents_invoked
    if has_retriever and has_general:
        return "hybrid"
    if has_retriever:
        return "rag"
    return "general"


def _safe_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, value)


def extract_token_usage(team_output: Any) -> dict[str, int] | None:
    """Sum token counts across the Coordinator leader and all invoked specialist runs."""
    metric_sources = [getattr(team_output, "metrics", None)]
    for member_run in getattr(team_output, "member_responses", None) or []:
        metric_sources.append(getattr(member_run, "metrics", None))

    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    for metrics in metric_sources:
        if metrics is None:
            continue
        inp = _safe_int(getattr(metrics, "input_tokens", 0))
        out = _safe_int(getattr(metrics, "output_tokens", 0))
        tot = _safe_int(getattr(metrics, "total_tokens", 0))
        input_tokens += inp
        output_tokens += out
        total_tokens += tot if tot > 0 else (inp + out)

    if input_tokens == 0 and output_tokens == 0 and total_tokens == 0:
        return None
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def build_response_from_team_output(
    team_output: Any,
    query: str,
    chunk_collector: Sequence[RetrievedChunk],
    elapsed_ms: float,
    query_id: str | None = None,
    in_post_hook: bool = False,
) -> AssistantResponse:
    """Extract factual execution metadata from a `TeamRunOutput` into `AssistantResponse`."""
    resolved_id = query_id or _new_query_id()
    agents_invoked = _extract_agents_invoked(team_output)
    tools_called = _extract_tools_called(team_output)
    retrieved_chunks = _deduplicate_chunks(chunk_collector)
    token_usage = extract_token_usage(team_output)

    status = getattr(team_output, "status", None)
    is_completed = status == RunStatus.completed or (in_post_hook and status == RunStatus.running)
    if not is_completed:
        raw_error = str(
            getattr(team_output, "content", None) or "Coordinator run did not complete."
        )
        safe_error = redact_text(raw_error)
        logger.error(
            "Coordinator query_id=%s ended with status=%s: %s",
            resolved_id,
            status,
            safe_error,
        )
        return AssistantResponse(
            query=query,
            answer=safe_error,
            query_mode="error",
            agents_invoked=agents_invoked,
            tools_called=tools_called,
            retrieved_chunks=retrieved_chunks,
            elapsed_ms=elapsed_ms,
            error=safe_error,
            query_id=resolved_id,
            token_usage=token_usage,
        )

    query_mode = _determine_query_mode(
        agents_invoked,
        has_retrieved_chunks=bool(retrieved_chunks),
    )
    answer = str(getattr(team_output, "content", "") or "").strip()
    return AssistantResponse(
        query=query,
        answer=answer,
        query_mode=query_mode,
        agents_invoked=agents_invoked,
        tools_called=tools_called,
        retrieved_chunks=retrieved_chunks,
        elapsed_ms=elapsed_ms,
        query_id=resolved_id,
        token_usage=token_usage,
    )


def build_query_trace(response: AssistantResponse, model_id: str) -> QueryTrace:
    """Convert an `AssistantResponse` into a metadata-only `QueryTrace` JSONL record."""
    chunk_summaries = [
        TraceChunkSummary(
            chunk_id=chunk.chunk_id,
            source_filename=chunk.source_filename,
            page_number=chunk.page_number,
            similarity_score=chunk.similarity_score,
        )
        for chunk in response.retrieved_chunks
    ]
    return QueryTrace(
        query_id=response.query_id or _new_query_id(),
        timestamp=datetime.now(UTC).isoformat(),
        query_preview=redact_text(response.query[:MAX_QUERY_PREVIEW_LENGTH]),
        query_mode=response.query_mode,
        agents_invoked=list(response.agents_invoked),
        tools_called=list(response.tools_called),
        retrieved_chunks=chunk_summaries,
        model_id=model_id,
        elapsed_ms=response.elapsed_ms,
        token_usage=response.token_usage,
        error=redact_text(response.error) if response.error else None,
    )


def run_query(
    coordinator: Team,
    query: str,
    chunk_collector: list[RetrievedChunk],
) -> AssistantResponse:
    """Validate input, run the Coordinator team, and return factual execution metadata."""
    query_id = _new_query_id()
    cleaned_query = query.strip() if isinstance(query, str) else ""
    if not cleaned_query:
        return AssistantResponse(
            query=cleaned_query,
            answer="Invalid query: please provide a non-empty question.",
            query_mode="error",
            error="Query must not be empty.",
            query_id=query_id,
        )
    if len(cleaned_query) > MAX_QUERY_LENGTH:
        return AssistantResponse(
            query=cleaned_query[:MAX_QUERY_LENGTH],
            answer=f"Invalid query: maximum length is {MAX_QUERY_LENGTH} characters.",
            query_mode="error",
            error=f"Query exceeds maximum length of {MAX_QUERY_LENGTH} characters.",
            query_id=query_id,
        )

    chunk_collector.clear()
    start_time = time.perf_counter()

    try:
        team_output = coordinator.run(cleaned_query)
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        safe_error = redact_text(str(exc))
        logger.error("Coordinator query_id=%s failed: %s", query_id, safe_error)
        return AssistantResponse(
            query=cleaned_query,
            answer="Sorry, an error occurred while running the research assistant.",
            query_mode="error",
            retrieved_chunks=_deduplicate_chunks(chunk_collector),
            elapsed_ms=elapsed_ms,
            error=safe_error,
            query_id=query_id,
        )

    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    response = build_response_from_team_output(
        team_output=team_output,
        query=cleaned_query,
        chunk_collector=chunk_collector,
        elapsed_ms=elapsed_ms,
        query_id=query_id,
    )

    if response.query_mode != "error":
        logger.info(
            "Completed query_id=%s mode=%s agents=%s tools=%d chunks=%d elapsed_ms=%.2f",
            response.query_id,
            response.query_mode,
            response.agents_invoked,
            len(response.tools_called),
            len(response.retrieved_chunks),
            response.elapsed_ms,
        )
    return response
