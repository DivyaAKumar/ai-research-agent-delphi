"""Shared Pydantic v2 data contracts for tools, retrieval, and agent summaries."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class RetrievedChunk(BaseModel):
    """A single document chunk returned by vector retrieval."""

    chunk_id: str = Field(min_length=1)
    source_filename: str = Field(min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    chunk_index: int = Field(ge=0)
    content: str
    similarity_score: float = Field(ge=-1.0, le=1.0)


class CalculatorInput(BaseModel):
    """Validated input for the safe AST calculator tool."""

    model_config = ConfigDict(str_strip_whitespace=True)

    expression: str = Field(min_length=1, max_length=200)


class CalculatorOutput(BaseModel):
    """Structured output returned by the calculator tool."""

    expression: str
    result: float | None = None
    error: str | None = None


class SearchResult(BaseModel):
    """A single web search hit returned by the search tool."""

    title: str
    snippet: str
    url: str


class WebSearchInput(BaseModel):
    """Validated input for the web search tool."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=300)
    max_results: int = Field(default=3, ge=1, le=5)


class WebSearchOutput(BaseModel):
    """Structured output returned by the web search tool."""

    query: str
    results: list[SearchResult] = Field(default_factory=list)
    error: str | None = None


class DocumentLookupInput(BaseModel):
    """Validated input for the document lookup tool."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=4, ge=1, le=10)


class DocumentLookupOutput(BaseModel):
    """Structured output returned by the document lookup tool."""

    query: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    found: bool = False
    error: str | None = None


class ToolCallSummary(BaseModel):
    """Compact summary of a tool invocation for logging, debugging, or UI display."""

    tool_name: str
    inputs: dict[str, Any]
    output_summary: str
    error: str | None = None


class AssistantResponse(BaseModel):
    """Structured final response and execution metadata returned by the Coordinator."""

    query: str
    answer: str
    query_mode: Literal["general", "rag", "hybrid", "error"]
    agents_invoked: list[str] = Field(default_factory=list)
    tools_called: list[ToolCallSummary] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    elapsed_ms: float = Field(default=0.0, ge=0.0)
    error: str | None = None
    query_id: str | None = None
    token_usage: dict[str, int] | None = None


class TraceChunkSummary(BaseModel):
    """Metadata-only chunk record written to execution traces (excludes raw body text)."""

    chunk_id: str = Field(min_length=1)
    source_filename: str = Field(min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    similarity_score: float = Field(ge=-1.0, le=1.0)


class QueryTrace(BaseModel):
    """One append-only JSONL execution trace record for a single assistant query."""

    query_id: str = Field(min_length=1)
    timestamp: str
    query_preview: str = Field(max_length=200)
    query_mode: Literal["general", "rag", "hybrid", "error"]
    agents_invoked: list[str] = Field(default_factory=list)
    tools_called: list[ToolCallSummary] = Field(default_factory=list)
    retrieved_chunks: list[TraceChunkSummary] = Field(default_factory=list)
    model_id: str
    elapsed_ms: float = Field(default=0.0, ge=0.0)
    token_usage: dict[str, int] | None = None
    error: str | None = None
