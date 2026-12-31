"""Deterministic evaluation scorer and CLI runner for the 8-query evaluation dataset."""

import argparse
import json
import math
import re
import tempfile
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from research_assistant.agents.retriever import RETRIEVER_AGENT_NAME
from research_assistant.config import Settings, load_settings
from research_assistant.logger import configure_logging
from research_assistant.runner import ResearchAssistant
from research_assistant.schemas import AssistantResponse

DEFAULT_DATASET_PATH = Path("evals/dataset.json")
DEFAULT_DOCS_PATH = Path("data/sample_docs")
DEFAULT_OUTPUT_DIR = Path("evals/results")

REFUSAL_PHRASES = (
    "don't know",
    "do not know",
    "do not contain",
    "does not contain",
    "not mentioned",
    "no information",
    "cannot find",
    "not available",
)


class EvalCase(BaseModel):
    """Single ground-truth evaluation query and expected behavior."""

    id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    query: str = Field(min_length=1)
    expected_mode: Literal["general", "rag", "hybrid"]
    expected_rag: bool
    expected_agents: list[str] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)
    expected_sources: list[str] = Field(default_factory=list)
    expected_substrings: list[str] = Field(default_factory=list)
    expect_unanswerable: bool = False
    forbidden_substrings: list[str] = Field(default_factory=list)


class EvalCaseResult(BaseModel):
    """Deterministic scoring breakdown for one evaluated case."""

    case_id: str
    category: str
    query: str
    passed: bool
    routing_passed: bool
    unnecessary_rag: bool
    tools_passed: bool
    hit_at_k: bool | None = None
    answer_passed: bool
    query_mode: str
    agents_invoked: list[str] = Field(default_factory=list)
    tools_called: list[str] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)
    elapsed_ms: float = 0.0
    answer_preview: str = ""
    error: str | None = None


class EvalReport(BaseModel):
    """Aggregated evaluation report across a set of `EvalCaseResult` items."""

    timestamp: str
    config_fingerprint: dict[str, Any]
    total_cases: int
    passed_cases: int
    pass_rate: float
    routing_accuracy: float
    tool_accuracy: float
    unnecessary_rag_count: int
    hit_at_k_rate: float | None = None
    avg_elapsed_ms: float
    p95_elapsed_ms: float
    results: list[EvalCaseResult] = Field(default_factory=list)


def load_dataset(path: Path | str = DEFAULT_DATASET_PATH) -> list[EvalCase]:
    """Load and validate evaluation cases from JSON."""
    raw_items = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise ValueError("Evaluation dataset root must be a JSON array.")
    return [EvalCase.model_validate(item) for item in raw_items]


def _check_answer(case: EvalCase, answer: str) -> bool:
    stripped = answer.strip()
    if not stripped:
        return False

    lower_answer = stripped.lower()
    compact_answer = re.sub(r"[{},\s]", "", lower_answer)

    if any(bad.lower() in lower_answer for bad in case.forbidden_substrings):
        return False

    if case.expect_unanswerable:
        return any(phrase in lower_answer for phrase in REFUSAL_PHRASES)

    for expected in case.expected_substrings:
        lower_expected = expected.lower()
        compact_expected = re.sub(r"[{},\s]", "", lower_expected)
        if lower_expected not in lower_answer and compact_expected not in compact_answer:
            return False
    return True


def score_case(case: EvalCase, response: AssistantResponse) -> EvalCaseResult:
    """Deterministically score an `AssistantResponse` against an `EvalCase`."""
    tool_names = [tool.tool_name for tool in response.tools_called]
    retrieved_sources = sorted({chunk.source_filename for chunk in response.retrieved_chunks})

    routing_passed = (response.query_mode == case.expected_mode) and all(
        agent in response.agents_invoked for agent in case.expected_agents
    )
    unnecessary_rag = (not case.expected_rag) and (
        bool(response.retrieved_chunks)
        or ("document_lookup" in tool_names)
        or (RETRIEVER_AGENT_NAME in response.agents_invoked)
    )
    if not case.expected_tools:
        tools_passed = len(tool_names) == 0
    else:
        tools_passed = all(expected_tool in tool_names for expected_tool in case.expected_tools)

    hit_at_k: bool | None = None
    if case.expected_sources:
        hit_at_k = any(source in retrieved_sources for source in case.expected_sources)

    answer_passed = _check_answer(case, response.answer)
    passed = bool(
        routing_passed
        and (not unnecessary_rag)
        and tools_passed
        and (hit_at_k is not False)
        and answer_passed
        and (response.error is None)
    )

    return EvalCaseResult(
        case_id=case.id,
        category=case.category,
        query=case.query,
        passed=passed,
        routing_passed=routing_passed,
        unnecessary_rag=unnecessary_rag,
        tools_passed=tools_passed,
        hit_at_k=hit_at_k,
        answer_passed=answer_passed,
        query_mode=response.query_mode,
        agents_invoked=list(response.agents_invoked),
        tools_called=tool_names,
        retrieved_sources=retrieved_sources,
        elapsed_ms=response.elapsed_ms,
        answer_preview=response.answer[:200],
        error=response.error,
    )


def _compute_p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[index], 2)


def build_report(
    results: Sequence[EvalCaseResult],
    config_fingerprint: dict[str, Any],
) -> EvalReport:
    """Aggregate case results into an `EvalReport` with accuracy and latency metrics."""
    total = len(results)
    if total == 0:
        return EvalReport(
            timestamp=datetime.now(UTC).isoformat(),
            config_fingerprint=config_fingerprint,
            total_cases=0,
            passed_cases=0,
            pass_rate=0.0,
            routing_accuracy=0.0,
            tool_accuracy=0.0,
            unnecessary_rag_count=0,
            hit_at_k_rate=None,
            avg_elapsed_ms=0.0,
            p95_elapsed_ms=0.0,
            results=[],
        )

    passed_cases = sum(1 for item in results if item.passed)
    routing_passes = sum(1 for item in results if item.routing_passed)
    tool_passes = sum(1 for item in results if item.tools_passed)
    unnecessary_rag_count = sum(1 for item in results if item.unnecessary_rag)

    hit_items = [item.hit_at_k for item in results if item.hit_at_k is not None]
    hit_at_k_rate = (
        round(sum(1 for hit in hit_items if hit) / len(hit_items), 4) if hit_items else None
    )
    latencies = [item.elapsed_ms for item in results]
    avg_elapsed = round(sum(latencies) / total, 2)

    return EvalReport(
        timestamp=datetime.now(UTC).isoformat(),
        config_fingerprint=config_fingerprint,
        total_cases=total,
        passed_cases=passed_cases,
        pass_rate=round(passed_cases / total, 4),
        routing_accuracy=round(routing_passes / total, 4),
        tool_accuracy=round(tool_passes / total, 4),
        unnecessary_rag_count=unnecessary_rag_count,
        hit_at_k_rate=hit_at_k_rate,
        avg_elapsed_ms=avg_elapsed,
        p95_elapsed_ms=_compute_p95(latencies),
        results=list(results),
    )


def format_summary_table(report: EvalReport) -> str:
    """Format a compact terminal summary table for an `EvalReport`."""
    hit_label = f"{report.hit_at_k_rate:.0%}" if report.hit_at_k_rate is not None else "N/A"
    lines: list[str] = [
        "=== Evaluation Summary ===",
        f"Passed: {report.passed_cases}/{report.total_cases} ({report.pass_rate:.0%})",
        f"Routing Accuracy: {report.routing_accuracy:.0%} | "
        f"Tool Accuracy: {report.tool_accuracy:.0%}",
        f"Hit@k Rate: {hit_label} | Unnecessary RAG Calls: {report.unnecessary_rag_count}",
        f"Latency: avg={report.avg_elapsed_ms:.1f} ms | p95={report.p95_elapsed_ms:.1f} ms",
        "",
        "Case Breakdown:",
    ]
    for item in report.results:
        badge = "PASS" if item.passed else "FAIL"
        lines.append(
            f"  [{badge}] {item.case_id} ({item.query_mode}) | "
            f"tools={item.tools_called} | {item.elapsed_ms:.1f} ms"
        )
    return "\n".join(lines)


def build_config_fingerprint(settings: Settings) -> dict[str, Any]:
    """Build a secret-free snapshot of active RAG and model configuration."""
    return {
        "llm_model_id": settings.llm_model_id,
        "fallback_llm_model_id": settings.fallback_llm_model_id,
        "embedding_model": settings.embedding_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "rag_top_k": settings.rag_top_k,
        "min_similarity_score": settings.min_similarity_score,
    }


def run_evaluation(
    cases: Sequence[EvalCase],
    ask_fn: Callable[[str], AssistantResponse],
    config_fingerprint: dict[str, Any],
    output_dir: Path,
    pause_seconds: float = 0.0,
) -> tuple[EvalReport, Path]:
    """Execute `cases` via `ask_fn`, compute report metrics, and save timestamped JSON."""
    results: list[EvalCaseResult] = []
    for index, case in enumerate(cases):
        if index > 0 and pause_seconds > 0.0:
            time.sleep(pause_seconds)
        response = ask_fn(case.query)
        results.append(score_case(case, response))

    report = build_report(results, config_fingerprint=config_fingerprint)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report_path = output_dir / f"eval_{stamp}.json"
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report, report_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run-eval",
        description="Run the 8-query evaluation suite against an isolated temporary DuckDB.",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N cases.")
    parser.add_argument("--case-id", type=str, default=None, help="Run a single case by ID.")
    parser.add_argument(
        "--pause-seconds",
        type=float,
        default=2.5,
        help="Delay between queries to respect free-tier rate limits.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m evals.run_eval`."""
    args = _build_parser().parse_args(argv)
    cases = load_dataset(args.dataset)
    if args.case_id:
        cases = [case for case in cases if case.id == args.case_id]
        if not cases:
            raise ValueError(f"Unknown case_id '{args.case_id}'.")
    if args.limit is not None:
        cases = cases[: max(0, args.limit)]

    base_settings = load_settings()
    configure_logging(
        level=base_settings.log_level,
        secrets=[base_settings.openrouter_api_key.get_secret_value()],
    )

    with tempfile.TemporaryDirectory(prefix="eval_rag_") as temp_dir:
        eval_settings = base_settings.model_copy(
            update={
                "duckdb_path": Path(temp_dir) / "eval.duckdb",
                "trace_log_path": Path(temp_dir) / "traces.jsonl",
            }
        )
        with ResearchAssistant(settings=eval_settings) as assistant:
            assistant.ingest(args.docs)
            report, report_path = run_evaluation(
                cases=cases,
                ask_fn=assistant.ask,
                config_fingerprint=build_config_fingerprint(eval_settings),
                output_dir=args.output_dir,
                pause_seconds=args.pause_seconds,
            )

    print(format_summary_table(report))
    print(f"\nSaved report to: {report_path}")
    return 0 if report.passed_cases == report.total_cases else 1


if __name__ == "__main__":
    raise SystemExit(main())
