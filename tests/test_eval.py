"""Offline tests for the Module 8 evaluation dataset, deterministic scorer, and runner."""

from pathlib import Path

from evals.run_eval import (
    DEFAULT_DATASET_PATH,
    EvalCase,
    build_report,
    format_summary_table,
    load_dataset,
    run_evaluation,
    score_case,
)
from research_assistant.schemas import AssistantResponse, RetrievedChunk, ToolCallSummary


def _chunk(filename: str = "annual_report.pdf") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{filename}::c0",
        source_filename=filename,
        page_number=1,
        chunk_index=0,
        content="Sample text",
        similarity_score=0.85,
    )


def test_default_dataset_contains_all_eight_expected_scenarios() -> None:
    cases = load_dataset(DEFAULT_DATASET_PATH)

    assert len(cases) == 8
    assert [case.id for case in cases] == [
        "q1_general",
        "q2_calculator",
        "q3_rag_pdf",
        "q4_rag_markdown",
        "q5_web_search",
        "q6_hybrid",
        "q7_unanswerable",
        "q8_ambiguous",
    ]


def test_score_case_handles_latex_numbers_and_clean_pass() -> None:
    case = EvalCase(
        id="calc",
        category="calculator",
        query="15000 * 1.08^5",
        expected_mode="general",
        expected_rag=False,
        expected_agents=["General Agent"],
        expected_tools=["calculate"],
        expected_substrings=["22039"],
    )
    response = AssistantResponse(
        query=case.query,
        answer=r"Result is \(\mathbf{22{,}039.92}\).",
        query_mode="general",
        agents_invoked=["General Agent"],
        tools_called=[
            ToolCallSummary(
                tool_name="calculate",
                inputs={"expression": "15000 * (1.08 ** 5)"},
                output_summary="result=22039.92115200001",
            )
        ],
        elapsed_ms=120.0,
    )

    result = score_case(case, response)
    assert result.passed is True
    assert result.routing_passed is True
    assert result.unnecessary_rag is False
    assert result.tools_passed is True
    assert result.answer_passed is True


def test_score_case_flags_unnecessary_rag_wrong_routing_and_missing_tools() -> None:
    case = EvalCase(
        id="trivia",
        category="general",
        query="Process vs thread?",
        expected_mode="general",
        expected_rag=False,
        expected_agents=["General Agent"],
        expected_tools=[],
    )
    bad_response = AssistantResponse(
        query=case.query,
        answer="A process has isolated memory.",
        query_mode="hybrid",
        agents_invoked=["Retriever Agent", "General Agent"],
        tools_called=[
            ToolCallSummary(
                tool_name="document_lookup",
                inputs={"query": "process thread"},
                output_summary="found=True, 1 chunk(s)",
            )
        ],
        retrieved_chunks=[_chunk("project_notes.txt")],
        elapsed_ms=400.0,
    )

    result = score_case(case, bad_response)
    assert result.passed is False
    assert result.routing_passed is False
    assert result.unnecessary_rag is True
    assert result.tools_passed is False


def test_score_case_checks_hit_at_k_and_unanswerable_refusal() -> None:
    rag_case = EvalCase(
        id="rag",
        category="rag_pdf",
        query="Revenue?",
        expected_mode="rag",
        expected_rag=True,
        expected_agents=["Retriever Agent"],
        expected_tools=["document_lookup"],
        expected_sources=["annual_report.pdf"],
        expected_substrings=["120"],
    )
    miss_response = AssistantResponse(
        query="Revenue?",
        answer="Revenue was $120M.",
        query_mode="rag",
        agents_invoked=["Retriever Agent"],
        tools_called=[
            ToolCallSummary(
                tool_name="document_lookup",
                inputs={"query": "Revenue"},
                output_summary="found=True, 1 chunk(s)",
            )
        ],
        retrieved_chunks=[_chunk("company_policy.md")],
        elapsed_ms=300.0,
    )
    miss_result = score_case(rag_case, miss_response)
    assert miss_result.hit_at_k is False
    assert miss_result.passed is False

    unanswerable_case = EvalCase(
        id="unans",
        category="unanswerable",
        query="Dental limit?",
        expected_mode="rag",
        expected_rag=True,
        expected_agents=["Retriever Agent"],
        expected_tools=["document_lookup"],
        expect_unanswerable=True,
        forbidden_substrings=["$"],
    )
    honest_response = AssistantResponse(
        query="Dental limit?",
        answer="I don't know — the uploaded documents do not contain this information.",
        query_mode="rag",
        agents_invoked=["Retriever Agent"],
        tools_called=[
            ToolCallSummary(
                tool_name="document_lookup",
                inputs={"query": "Dental"},
                output_summary="found=False, 0 chunk(s)",
            )
        ],
        elapsed_ms=200.0,
    )
    hallucinated_response = honest_response.model_copy(
        update={"answer": "I don't know for sure, maybe $500 per year."}
    )
    assert score_case(unanswerable_case, honest_response).passed is True
    assert score_case(unanswerable_case, hallucinated_response).passed is False


def test_build_report_format_table_and_run_evaluation_offline(tmp_path: Path) -> None:
    cases = [
        EvalCase(
            id="c1",
            category="general",
            query="Hi",
            expected_mode="general",
            expected_rag=False,
            expected_agents=["General Agent"],
            expected_tools=[],
        ),
        EvalCase(
            id="c2",
            category="rag",
            query="Rev?",
            expected_mode="rag",
            expected_rag=True,
            expected_agents=["Retriever Agent"],
            expected_tools=["document_lookup"],
            expected_sources=["annual_report.pdf"],
            expected_substrings=["120"],
        ),
    ]

    responses = {
        "Hi": AssistantResponse(
            query="Hi",
            answer="Hello.",
            query_mode="general",
            agents_invoked=["General Agent"],
            elapsed_ms=100.0,
        ),
        "Rev?": AssistantResponse(
            query="Rev?",
            answer="FY2025 revenue was $120M.",
            query_mode="rag",
            agents_invoked=["Retriever Agent"],
            tools_called=[
                ToolCallSummary(
                    tool_name="document_lookup",
                    inputs={"query": "Rev"},
                    output_summary="found=True, 1 chunk(s)",
                )
            ],
            retrieved_chunks=[_chunk("annual_report.pdf")],
            elapsed_ms=500.0,
        ),
    }

    fingerprint = {"llm_model_id": "test-model", "min_similarity_score": 0.65}
    report, report_path = run_evaluation(
        cases=cases,
        ask_fn=lambda query: responses[query],
        config_fingerprint=fingerprint,
        output_dir=tmp_path / "results",
    )

    assert report_path.exists()
    assert report.total_cases == 2
    assert report.passed_cases == 2
    assert report.routing_accuracy == 1.0
    assert report.tool_accuracy == 1.0
    assert report.hit_at_k_rate == 1.0
    assert report.unnecessary_rag_count == 0
    assert report.avg_elapsed_ms == 300.0
    assert report.p95_elapsed_ms == 500.0

    table = format_summary_table(report)
    assert "Passed: 2/2 (100%)" in table
    assert "[PASS] c2 (rag)" in table

    empty_report = build_report([], config_fingerprint=fingerprint)
    assert empty_report.total_cases == 0
    assert empty_report.hit_at_k_rate is None
