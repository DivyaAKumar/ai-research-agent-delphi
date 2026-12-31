"""Thin Agno AgentOS entry point exposing the AI Research Assistant to Agno UI."""

import time
from collections.abc import Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Any

from agno.db.sqlite import SqliteDb
from agno.os import AgentOS
from agno.run.team import TeamRunOutput
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from research_assistant.agents.coordinator import (
    build_query_trace,
    build_response_from_team_output,
)
from research_assistant.config import Settings, load_settings
from research_assistant.logger import configure_logging, get_logger, write_trace
from research_assistant.runner import ResearchAssistant
from research_assistant.schemas import RetrievedChunk, ToolCallSummary

AGENT_OS_ID = "ai-research-assistant"
AGENT_OS_NAME = "AI Research Assistant"
AGENT_OS_DESCRIPTION = "Multi-agent AI Research Assistant with RAG, Calculator, and Web Search."
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7777
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_CONTEXT_PREVIEW_CHARS = 200
EXECUTION_SUMMARY_MARKER = "**Execution Summary:**"
RETRIEVED_CONTEXT_HEADER = "<summary>Retrieved Context"
EMPTY_CONTEXT_NOTE = "_Retrieved Context: None (RAG was not invoked / no matching chunks)._"


class UrlIngestRequest(BaseModel):
    """Request body for `POST /documents/url`."""

    url: str


logger = get_logger(__name__)
_cached_app: FastAPI | None = None


def _deduplicate_chunks(chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
    unique: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id not in seen_ids:
            seen_ids.add(chunk.chunk_id)
            unique.append(chunk)
    return unique


def _truncate_preview(text: str, max_chars: int = MAX_CONTEXT_PREVIEW_CHARS) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) > max_chars:
        collapsed = collapsed[:max_chars].rstrip() + "..."
    return collapsed.replace("`", "'")


def _format_retrieved_context_markdown(chunks: Sequence[RetrievedChunk]) -> str:
    chunk_word = "chunk" if len(chunks) == 1 else "chunks"
    sources = ", ".join(dict.fromkeys(chunk.source_filename for chunk in chunks))
    lines: list[str] = [
        "<details>",
        f"<summary>Retrieved Context ({len(chunks)} {chunk_word} — {sources})</summary>",
        "",
    ]
    for index, chunk in enumerate(chunks, start=1):
        page_label = f"page {chunk.page_number}" if chunk.page_number is not None else "page N/A"
        preview = _truncate_preview(chunk.content)
        lines.append(
            f"{index}. `{chunk.source_filename}` ({page_label}, "
            f"score `{chunk.similarity_score:.4f}`): `{preview}`"
        )
    lines.extend(["", "</details>"])
    return "\n".join(lines)


def format_ui_footer(
    query_mode: str,
    agents_invoked: Sequence[str],
    tools_called: Sequence[ToolCallSummary],
    retrieved_chunks: Sequence[RetrievedChunk],
) -> str:
    """Render a compact Execution Summary and Retrieved Context Markdown footer for Agno UI."""
    unique_chunks = _deduplicate_chunks(retrieved_chunks)
    agents_label = ", ".join(agents_invoked) if agents_invoked else "Coordinator (direct)"
    unique_tools = list(dict.fromkeys(tool.tool_name for tool in tools_called))
    tools_label = ", ".join(unique_tools) if unique_tools else "None"
    summary_line = (
        f"{EXECUTION_SUMMARY_MARKER} Mode: `{query_mode}` | "
        f"Handled by: {agents_label} | Tools: {tools_label}"
    )
    context_section = (
        _format_retrieved_context_markdown(unique_chunks) if unique_chunks else EMPTY_CONTEXT_NOTE
    )
    return f"---\n\n{summary_line}\n\n{context_section}"


def _ingest_attached_files(run_input: Any, assistant: ResearchAssistant) -> None:
    """Ingest Agno UI paperclip attachments into DuckDB and strip raw bytes from LLM input."""
    attached_files = getattr(run_input, "files", None)
    if not attached_files:
        return

    indexed_names: list[str] = []
    failed_notes: list[str] = []
    for attached in attached_files:
        file_name = (
            getattr(attached, "filename", None) or getattr(attached, "name", None) or "upload.txt"
        )
        try:
            get_bytes = getattr(attached, "get_content_bytes", None)
            raw_bytes = get_bytes() if callable(get_bytes) else getattr(attached, "content", None)
            if not isinstance(raw_bytes, bytes) or not raw_bytes:
                raise ValueError("Attachment contains no readable bytes.")
            result = assistant.ingest_uploaded_bytes(str(file_name), raw_bytes)
            if result.status == "failed":
                failed_notes.append(f"{file_name}: {result.error or 'ingestion failed'}")
            else:
                indexed_names.append(result.source_filename)
        except (OSError, ValueError) as exc:
            failed_notes.append(f"{file_name}: {exc}")

    run_input.files = []
    notes: list[str] = []
    if indexed_names:
        notes.append(f"[Uploaded and indexed: {', '.join(indexed_names)}]")
    if failed_notes:
        notes.append(f"[Upload failed: {'; '.join(failed_notes)}]")
    if notes:
        existing_text = str(getattr(run_input, "input_content", "") or "").strip()
        suffix = "\n".join(notes)
        run_input.input_content = f"{existing_text}\n\n{suffix}" if existing_text else suffix


def make_retrieved_context_hooks(
    chunk_collector: list[RetrievedChunk],
    settings: Settings | None = None,
    assistant: ResearchAssistant | None = None,
) -> tuple[Callable[..., None], Callable[[TeamRunOutput], None]]:
    """Build per-turn pre/post hooks for Agno UI upload, summary/context, and JSONL tracing."""
    turn_state: dict[str, Any] = {}

    def clear_chunks_pre_hook(run_input: Any = None) -> None:
        chunk_collector.clear()
        if assistant is not None and run_input is not None:
            _ingest_attached_files(run_input, assistant)
        turn_state["start_time"] = time.perf_counter()
        input_content = getattr(run_input, "input_content", None)
        turn_state["query"] = str(input_content) if input_content is not None else ""

    def append_context_post_hook(run_output: TeamRunOutput) -> None:
        start_time = turn_state.get("start_time")
        elapsed_ms = (
            round((time.perf_counter() - start_time) * 1000.0, 2)
            if isinstance(start_time, float)
            else 0.0
        )
        unique_chunks = _deduplicate_chunks(chunk_collector)
        query_text = str(getattr(run_output, "input", None) or turn_state.get("query", ""))
        snapshot = build_response_from_team_output(
            team_output=run_output,
            query=query_text,
            chunk_collector=unique_chunks,
            elapsed_ms=elapsed_ms,
            in_post_hook=True,
        )

        current_content = str(run_output.content or "")
        if (
            EXECUTION_SUMMARY_MARKER not in current_content
            and RETRIEVED_CONTEXT_HEADER not in current_content
        ):
            footer = format_ui_footer(
                query_mode=snapshot.query_mode,
                agents_invoked=snapshot.agents_invoked,
                tools_called=snapshot.tools_called,
                retrieved_chunks=snapshot.retrieved_chunks,
            )
            run_output.content = f"{current_content}\n\n{footer}" if current_content else footer

        if settings is not None and settings.enable_tracing:
            trace = build_query_trace(snapshot, model_id=settings.llm_model_id)
            try:
                write_trace(
                    trace,
                    trace_path=settings.trace_log_path,
                    secrets=[settings.openrouter_api_key.get_secret_value()],
                )
            except OSError as exc:
                logger.warning(
                    "Failed to write UI execution trace to '%s': %s",
                    settings.trace_log_path,
                    exc,
                )

    return clear_chunks_pre_hook, append_context_post_hook


def create_agent_os(
    settings: Settings | None = None,
    assistant: ResearchAssistant | None = None,
    session_db: SqliteDb | None = None,
) -> AgentOS:
    """Create an Agno `AgentOS` instance wired to the shared `ResearchAssistant` runner."""
    effective_settings = settings or load_settings()
    configure_logging(
        level=effective_settings.log_level,
        secrets=[effective_settings.openrouter_api_key.get_secret_value()],
    )

    if session_db is None:
        effective_settings.session_db_path.parent.mkdir(parents=True, exist_ok=True)
        effective_db = SqliteDb(db_file=str(effective_settings.session_db_path))
    else:
        effective_db = session_db

    owns_assistant = assistant is None
    effective_assistant = assistant or ResearchAssistant(settings=effective_settings)
    pre_hook, post_hook = make_retrieved_context_hooks(
        effective_assistant.chunk_collector,
        settings=effective_settings,
        assistant=effective_assistant,
    )
    team = effective_assistant.build_team(
        pre_hooks=[pre_hook],
        post_hooks=[post_hook],
        db=effective_db,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if owns_assistant:
                effective_assistant.close()

    return AgentOS(
        id=AGENT_OS_ID,
        name=AGENT_OS_NAME,
        description=AGENT_OS_DESCRIPTION,
        db=effective_db,
        teams=[team],
        lifespan=lifespan,
        telemetry=False,
    )


def _register_document_routes(app: FastAPI, assistant: ResearchAssistant) -> None:
    @app.post("/documents/upload")
    async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:  # noqa: B008
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=400,
                detail=f"Uploaded file exceeds maximum size of {MAX_UPLOAD_BYTES} bytes.",
            )
        try:
            result = assistant.ingest_uploaded_bytes(file.filename or "", data)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if result.status == "failed":
            raise HTTPException(status_code=400, detail=result.error or "Upload failed.")
        return asdict(result)

    @app.post("/documents/url")
    def ingest_url_route(payload: UrlIngestRequest) -> dict[str, Any]:
        try:
            result = assistant.ingest_url(payload.url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if result.status == "failed":
            raise HTTPException(status_code=400, detail=result.error or "URL ingestion failed.")
        return asdict(result)

    @app.get("/documents")
    def list_documents_route() -> dict[str, Any]:
        return {"documents": assistant.list_documents()}

    @app.delete("/documents/{filename}")
    def delete_document_route(filename: str) -> dict[str, bool]:
        if not assistant.delete_document(filename):
            raise HTTPException(status_code=404, detail=f"Document '{filename}' not found.")
        return {"deleted": True}


def create_app(
    settings: Settings | None = None,
    assistant: ResearchAssistant | None = None,
    session_db: SqliteDb | None = None,
) -> FastAPI:
    """Build and return the FastAPI app served by AgentOS with document management routes."""
    effective_settings = settings or load_settings()
    effective_assistant = assistant or ResearchAssistant(settings=effective_settings)
    agent_os = create_agent_os(
        settings=effective_settings,
        assistant=effective_assistant,
        session_db=session_db,
    )
    app = agent_os.get_app()
    _register_document_routes(app, effective_assistant)
    if assistant is None:
        original_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def _closing_lifespan(fastapi_app: FastAPI):
            async with original_lifespan(fastapi_app):
                try:
                    yield
                finally:
                    effective_assistant.close()

        app.router.lifespan_context = _closing_lifespan
    return app


def __getattr__(name: str) -> Any:
    """Lazily expose `app` so importing this module stays side-effect-free in unit tests."""
    global _cached_app
    if name == "app":
        if _cached_app is None:
            _cached_app = create_app()
        return _cached_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main() -> None:
    """Launch the local AgentOS server on `127.0.0.1:7777` for Agno UI connections."""
    effective_settings = load_settings()
    effective_assistant = ResearchAssistant(settings=effective_settings)
    agent_os = create_agent_os(settings=effective_settings, assistant=effective_assistant)
    app = agent_os.get_app()
    _register_document_routes(app, effective_assistant)
    original_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def _closing_lifespan(fastapi_app: FastAPI):
        async with original_lifespan(fastapi_app):
            try:
                yield
            finally:
                effective_assistant.close()

    app.router.lifespan_context = _closing_lifespan
    agent_os.serve(app=app, host=DEFAULT_HOST, port=DEFAULT_PORT)


if __name__ == "__main__":
    main()
