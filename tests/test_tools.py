"""Offline unit tests for shared schemas and Module 2 structured core tools."""

import pytest
from agno.tools.function import Function
from pydantic import ValidationError

from research_assistant.schemas import (
    CalculatorInput,
    CalculatorOutput,
    DocumentLookupInput,
    DocumentLookupOutput,
    RetrievedChunk,
    ToolCallSummary,
    WebSearchInput,
    WebSearchOutput,
)
from research_assistant.tools import (
    calculate,
    evaluate_expression,
    format_chunks_for_prompt,
    make_document_lookup_tool,
    search_web,
    web_search,
)


def _sample_chunk(
    chunk_id: str = "chunk-1",
    source_filename: str = "annual_report_2025.pdf",
    page_number: int | None = 4,
    chunk_index: int = 0,
    content: str = "FY2025 sales revenue reached $120.0M.",
    similarity_score: float = 0.82,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        source_filename=source_filename,
        page_number=page_number,
        chunk_index=chunk_index,
        content=content,
        similarity_score=similarity_score,
    )


# --- Schema tests ---


def test_valid_schemas_construct_and_strip_whitespace() -> None:
    chunk = _sample_chunk()
    calc_input = CalculatorInput(expression="  1 + 2  ")
    search_input = WebSearchInput(query="  DuckDB SQL  ", max_results=2)
    lookup_input = DocumentLookupInput(query="  annual revenue  ", top_k=5)
    summary = ToolCallSummary(
        tool_name="calculate",
        inputs={"expression": "1 + 2"},
        output_summary="3.0",
    )

    assert chunk.similarity_score == 0.82
    assert calc_input.expression == "1 + 2"
    assert search_input.query == "DuckDB SQL"
    assert search_input.max_results == 2
    assert lookup_input.query == "annual revenue"
    assert lookup_input.top_k == 5
    assert summary.error is None


@pytest.mark.parametrize(
    ("chunk_index", "similarity_score"),
    [(-1, 0.5), (0, 1.5), (0, -1.5)],
)
def test_retrieved_chunk_rejects_out_of_range_values(
    chunk_index: int, similarity_score: float
) -> None:
    with pytest.raises(ValidationError):
        _sample_chunk(chunk_index=chunk_index, similarity_score=similarity_score)


@pytest.mark.parametrize("expression", ["", "   ", "1" * 201])
def test_calculator_input_rejects_blank_or_oversized_expression(expression: str) -> None:
    with pytest.raises(ValidationError):
        CalculatorInput(expression=expression)


@pytest.mark.parametrize(
    ("query", "max_results"),
    [("", 3), ("   ", 3), ("DuckDB", 0), ("DuckDB", 6)],
)
def test_web_search_input_rejects_invalid_values(query: str, max_results: int) -> None:
    with pytest.raises(ValidationError):
        WebSearchInput(query=query, max_results=max_results)


@pytest.mark.parametrize(
    ("query", "top_k"),
    [("", 4), ("   ", 4), ("revenue", 0), ("revenue", 11)],
)
def test_document_lookup_input_rejects_invalid_values(query: str, top_k: int) -> None:
    with pytest.raises(ValidationError):
        DocumentLookupInput(query=query, top_k=top_k)


# --- Calculator tests ---


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("17 + 25", 42.0),
        ("10 - 3.5", 6.5),
        ("6 * 7", 42.0),
        ("10 / 4", 2.5),
        ("10 // 4", 2.0),
        ("10 % 4", 2.0),
        ("2 ** 8", 256.0),
        ("(2 + 3) * 4", 20.0),
        ("-5 + +2", -3.0),
        ("120000000 * 1.15", 138000000.0),
    ],
)
def test_calculator_evaluates_valid_arithmetic(expression: str, expected: float) -> None:
    output = evaluate_expression(expression)

    assert output.error is None
    assert output.result == pytest.approx(expected)


@pytest.mark.parametrize("expression", ["10 / 0", "10 // 0", "10 % 0"])
def test_calculator_handles_division_by_zero(expression: str) -> None:
    output = evaluate_expression(expression)

    assert output.result is None
    assert output.error is not None


@pytest.mark.parametrize("expression", ["2 + * 3", "   ", "1" * 201])
def test_calculator_handles_syntax_blank_and_oversized_inputs(expression: str) -> None:
    output = evaluate_expression(expression)

    assert output.result is None
    assert output.error is not None


@pytest.mark.parametrize(
    "payload",
    [
        "__import__('os').system('echo hi')",
        "open('file')",
        "(lambda x: x)(1)",
        "True + 1",
        "9 ** 9 ** 9",
        "(-4) ** 0.5",
    ],
)
def test_calculator_rejects_unsafe_or_disallowed_expressions(payload: str) -> None:
    output = evaluate_expression(payload)

    assert output.result is None
    assert output.error is not None


def test_calculate_wrapper_returns_valid_json() -> None:
    raw_json = calculate("17 + 25")
    parsed = CalculatorOutput.model_validate_json(raw_json)

    assert parsed.expression == "17 + 25"
    assert parsed.result == 42.0
    assert parsed.error is None


# --- Web search tests ---


def test_web_search_ranks_competitor_revenue_and_respects_max_results() -> None:
    output = search_web("competitor FY2025 annual sales revenue", max_results=2)

    assert output.error is None
    assert len(output.results) == 2
    assert all(
        "revenue" in r.snippet.lower() or "sales" in r.snippet.lower() for r in output.results
    )


def test_web_search_prioritizes_matching_topic() -> None:
    output = search_web("DuckDB analytical database", max_results=3)

    assert output.error is None
    assert len(output.results) >= 1
    assert "DuckDB" in output.results[0].title


def test_web_search_returns_empty_list_when_no_fixture_matches() -> None:
    output = search_web("weather forecast in Tokyo tomorrow")

    assert output.error is None
    assert output.results == []


@pytest.mark.parametrize(
    ("query", "max_results"),
    [("   ", 3), ("DuckDB", 0), ("DuckDB", 10)],
)
def test_web_search_returns_structured_error_for_invalid_input(
    query: str, max_results: int
) -> None:
    output = search_web(query=query, max_results=max_results)

    assert output.results == []
    assert output.error is not None


def test_web_search_wrapper_returns_valid_json() -> None:
    raw_json = web_search("Agno framework AgentOS", max_results=1)
    parsed = WebSearchOutput.model_validate_json(raw_json)

    assert parsed.error is None
    assert len(parsed.results) == 1
    assert "Agno" in parsed.results[0].title


# --- Document lookup tests ---


def test_document_lookup_returns_chunks_and_populates_collector() -> None:
    chunks = [_sample_chunk(chunk_id="c1"), _sample_chunk(chunk_id="c2", page_number=5)]
    collector: list[RetrievedChunk] = []

    def fake_retrieve(query: str, top_k: int) -> list[RetrievedChunk]:
        assert query == "sales revenue"
        assert top_k == 2
        return chunks

    tool = make_document_lookup_tool(fake_retrieve, chunk_collector=collector)
    parsed = DocumentLookupOutput.model_validate_json(tool("sales revenue", top_k=2))

    assert parsed.found is True
    assert parsed.error is None
    assert len(parsed.chunks) == 2
    assert collector == chunks


def test_document_lookup_handles_empty_results() -> None:
    collector: list[RetrievedChunk] = []
    tool = make_document_lookup_tool(lambda _q, _k: [], chunk_collector=collector)

    parsed = DocumentLookupOutput.model_validate_json(tool("missing topic"))

    assert parsed.found is False
    assert parsed.chunks == []
    assert parsed.error is None
    assert collector == []


def test_document_lookup_handles_retriever_exception_without_crashing() -> None:
    def failing_retrieve(_query: str, _top_k: int) -> list[RetrievedChunk]:
        raise RuntimeError("DuckDB locked")

    tool = make_document_lookup_tool(failing_retrieve)
    parsed = DocumentLookupOutput.model_validate_json(tool("sales revenue"))

    assert parsed.found is False
    assert parsed.chunks == []
    assert parsed.error is not None
    assert "DuckDB locked" in parsed.error


@pytest.mark.parametrize(("query", "top_k"), [("", 4), ("sales", 50)])
def test_document_lookup_rejects_invalid_input_without_calling_retriever(
    query: str, top_k: int
) -> None:
    was_called = False

    def spy_retrieve(_query: str, _top_k: int) -> list[RetrievedChunk]:
        nonlocal was_called
        was_called = True
        return []

    tool = make_document_lookup_tool(spy_retrieve)
    parsed = DocumentLookupOutput.model_validate_json(tool(query, top_k=top_k))

    assert was_called is False
    assert parsed.found is False
    assert parsed.error is not None


def test_format_chunks_for_prompt_wraps_xml_with_escaped_attributes() -> None:
    chunks = [
        _sample_chunk(source_filename='report "2025".pdf', page_number=3, content="Revenue $120M"),
        _sample_chunk(source_filename="notes.txt", page_number=None, content="No page metadata"),
    ]

    formatted = format_chunks_for_prompt(chunks)

    assert '<retrieved_document source="report &quot;2025&quot;.pdf" page="3">' in formatted
    assert "Revenue $120M" in formatted
    assert '<retrieved_document source="notes.txt" page="N/A">' in formatted
    assert "</retrieved_document>" in formatted
    assert format_chunks_for_prompt([]) == ""


# --- Agno compatibility check (offline) ---


def test_agno_registers_all_module_2_tools_cleanly() -> None:
    lookup_tool = make_document_lookup_tool(lambda _q, _k: [])

    calc_fn = Function.from_callable(calculate)
    search_fn = Function.from_callable(web_search)
    lookup_fn = Function.from_callable(lookup_tool)

    assert calc_fn.name == "calculate"
    assert search_fn.name == "web_search"
    assert lookup_fn.name == "document_lookup"
