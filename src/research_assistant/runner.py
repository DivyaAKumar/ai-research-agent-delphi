"""Shared runtime wiring connecting settings, RAG storage, specialist agents, and Coordinator."""

import socket
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from agno.team import Team

from research_assistant.agents import (
    build_coordinator,
    build_general_agent,
    build_retriever_agent,
    run_query,
)
from research_assistant.agents.coordinator import build_query_trace
from research_assistant.config import Settings
from research_assistant.llm import get_llm
from research_assistant.logger import get_logger, write_trace
from research_assistant.rag import (
    DuckDBStore,
    IngestionResult,
    LocalEmbedder,
    ingest_directory,
    ingest_file,
    retrieve,
)
from research_assistant.rag import ingest_url as ingest_url_to_store
from research_assistant.schemas import AssistantResponse, RetrievedChunk
from research_assistant.tools import make_document_lookup_tool

logger = get_logger(__name__)


class ResearchAssistant:
    """Reusable session wrapper shared by `cli.py` and future `ui.py`."""

    def __init__(
        self,
        settings: Settings,
        store: DuckDBStore | None = None,
        embedder: LocalEmbedder | None = None,
    ) -> None:
        self._settings = settings
        self._store = store if store is not None else DuckDBStore(settings.duckdb_path)
        self._owns_store = store is None
        self._embedder = embedder
        self._chunk_collector: list[RetrievedChunk] = []
        self._team: Team | None = None
        self._team_manifest: tuple[str, ...] = ()

    @property
    def chunk_collector(self) -> list[RetrievedChunk]:
        """Shared per-turn collector capturing chunks returned by `document_lookup`."""
        return self._chunk_collector

    def _get_embedder(self) -> LocalEmbedder:
        if self._embedder is None:
            self._embedder = LocalEmbedder(self._settings.embedding_model)
        return self._embedder

    def list_documents(self) -> list[dict[str, Any]]:
        """Return metadata for all documents currently indexed in DuckDB."""
        return self._store.list_documents()

    def _current_filenames(self) -> list[str]:
        return [doc["source_filename"] for doc in self.list_documents()]

    def ingest_uploaded_bytes(self, filename: str, data: bytes) -> IngestionResult:
        """Sanitize an uploaded filename, ingest via a temp directory, and leave zero leftovers."""
        safe_name = Path(filename).name.strip()
        if not safe_name or safe_name in {".", ".."}:
            raise ValueError("Uploaded filename must not be empty.")

        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_root = Path(tmp_dir)
            target = temp_root / safe_name
            target.write_bytes(data)
            result = ingest_file(
                target,
                store=self._store,
                embedder=self._get_embedder(),
                chunk_size=self._settings.chunk_size,
                chunk_overlap=self._settings.chunk_overlap,
                allowed_root=temp_root,
            )
        self._team_manifest = ()
        return result

    def ingest_url(
        self,
        url: str,
        *,
        client: Any = None,
        resolver: Callable[..., list[Any]] = socket.getaddrinfo,
    ) -> IngestionResult:
        """Fetch a safe public URL and ingest extracted text into DuckDB."""
        result = ingest_url_to_store(
            url,
            store=self._store,
            embedder=self._get_embedder(),
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
            client=client,
            resolver=resolver,
        )
        self._team_manifest = ()
        return result

    def delete_document(self, source_filename: str) -> bool:
        """Delete a document and its chunks from DuckDB."""
        deleted = self._store.delete_document(source_filename)
        if deleted:
            self._team_manifest = ()
        return deleted

    def ingest(self, path: Path | str) -> list[IngestionResult]:
        """Ingest a file or directory and invalidate any cached Coordinator team."""
        target = Path(path)
        embedder = self._get_embedder()
        if target.is_dir():
            results = ingest_directory(
                target,
                store=self._store,
                embedder=embedder,
                chunk_size=self._settings.chunk_size,
                chunk_overlap=self._settings.chunk_overlap,
            )
        else:
            results = [
                ingest_file(
                    target,
                    store=self._store,
                    embedder=embedder,
                    chunk_size=self._settings.chunk_size,
                    chunk_overlap=self._settings.chunk_overlap,
                )
            ]
        self._team = None
        return results

    def build_team(
        self,
        pre_hooks: Sequence[Callable[..., Any]] | None = None,
        post_hooks: Sequence[Callable[..., Any]] | None = None,
        db: Any = None,
    ) -> Team:
        """Build the Coordinator Team with the current ingested filename manifest."""
        embedder = self._get_embedder()
        filenames = tuple(doc["source_filename"] for doc in self.list_documents())

        lookup_tool = make_document_lookup_tool(
            lambda query, top_k: retrieve(
                query,
                store=self._store,
                embedder=embedder,
                top_k=top_k,
                min_score=self._settings.min_similarity_score,
            ),
            chunk_collector=self._chunk_collector,
        )
        retriever_agent = build_retriever_agent(
            model=get_llm(self._settings),
            lookup_tool=lookup_tool,
        )
        general_agent = build_general_agent(model=get_llm(self._settings))
        self._team = build_coordinator(
            model=get_llm(self._settings),
            retriever_agent=retriever_agent,
            general_agent=general_agent,
            ingested_filenames=self._current_filenames,
            pre_hooks=pre_hooks,
            post_hooks=post_hooks,
            db=db,
        )
        self._team_manifest = filenames
        return self._team

    def ask(self, query: str) -> AssistantResponse:
        """Run a query through the Coordinator, refreshing the team if the corpus changed."""
        current_manifest = tuple(doc["source_filename"] for doc in self.list_documents())
        if self._team is None or current_manifest != self._team_manifest:
            self.build_team()
        assert self._team is not None
        response = run_query(self._team, query, self._chunk_collector)
        if self._settings.enable_tracing:
            try:
                trace = build_query_trace(response, model_id=self._settings.llm_model_id)
                write_trace(
                    trace,
                    trace_path=self._settings.trace_log_path,
                    secrets=[self._settings.openrouter_api_key.get_secret_value()],
                )
            except OSError as exc:
                logger.warning(
                    "Failed to write execution trace to '%s': %s",
                    self._settings.trace_log_path,
                    exc,
                )
        return response

    def close(self) -> None:
        """Close the DuckDB store when owned by this instance."""
        if self._owns_store:
            self._store.close()

    def __enter__(self) -> "ResearchAssistant":
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()
