"""Command-line interface for ingesting documents and querying the AI Research Assistant."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from research_assistant.config import load_settings
from research_assistant.logger import configure_logging
from research_assistant.rag import LocalEmbedder
from research_assistant.runner import ResearchAssistant
from research_assistant.schemas import AssistantResponse

DEFAULT_SAMPLE_DOCS_DIR = Path("data/sample_docs")


def format_response(response: AssistantResponse) -> str:
    """Format an `AssistantResponse` into readable answer, summary, and context sections."""
    agents_label = ", ".join(response.agents_invoked) if response.agents_invoked else "None"
    lines: list[str] = [
        "=== Final Answer ===",
        response.answer or "(empty response)",
        "",
        "=== Execution Summary ===",
        f"Mode: {response.query_mode}",
        f"Agents Invoked: {agents_label}",
    ]

    if response.tools_called:
        lines.append("Tools Called:")
        for tool in response.tools_called:
            lines.append(f"  - {tool.tool_name}({tool.inputs}) -> {tool.output_summary}")
    else:
        lines.append("Tools Called: None")

    lines.append(f"Latency: {response.elapsed_ms:.1f} ms")
    if response.error:
        lines.append(f"Error: {response.error}")

    lines.append("")
    lines.append("=== Retrieved Context ===")
    if response.retrieved_chunks:
        for index, chunk in enumerate(response.retrieved_chunks, start=1):
            page_label = (
                f"page {chunk.page_number}" if chunk.page_number is not None else "page N/A"
            )
            lines.append(
                f"[{index}] {chunk.source_filename} ({page_label}) | "
                f"score: {chunk.similarity_score:.4f}"
            )
            lines.append(chunk.content)
            if index < len(response.retrieved_chunks):
                lines.append("")
    else:
        lines.append("None (RAG was not invoked / no matching document chunks).")

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Construct the stdlib `argparse` CLI parser."""
    parser = argparse.ArgumentParser(
        prog="research-assistant",
        description="CLI for ingesting local documents and querying the AI Research Assistant.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Optional override path for the DuckDB knowledge database.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest a file or directory into DuckDB.")
    ingest_parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=DEFAULT_SAMPLE_DOCS_DIR,
        help=f"File or directory to ingest (default: {DEFAULT_SAMPLE_DOCS_DIR}).",
    )

    ingest_url_parser = subparsers.add_parser(
        "ingest-url",
        help="Fetch a public HTTP/HTTPS URL safely and ingest its text into DuckDB.",
    )
    ingest_url_parser.add_argument("url", help="Public http:// or https:// URL to ingest.")

    subparsers.add_parser("docs", help="List currently indexed documents.")

    ask_parser = subparsers.add_parser("ask", help="Ask a single question.")
    ask_parser.add_argument("query", help="Question to send to the Coordinator.")

    subparsers.add_parser("chat", help="Start an interactive CLI chat session.")
    return parser


def _print_ingestion_results(assistant: ResearchAssistant, target: Path) -> int:
    results = assistant.ingest(target)
    if not results:
        print(f"No supported documents found in '{target}'.")
        return 0

    for item in results:
        suffix = f" | error: {item.error}" if item.error else ""
        print(f"{item.source_filename}: {item.status} ({item.chunk_count} chunk(s)){suffix}")
    return 1 if any(item.status == "failed" for item in results) else 0


def _print_documents(assistant: ResearchAssistant) -> int:
    docs = assistant.list_documents()
    if not docs:
        print("No documents indexed yet.")
        return 0

    for doc in docs:
        print(
            f"- {doc['source_filename']} | chunks={doc['chunk_count']} | "
            f"ingested_at={doc['ingested_at']}"
        )
    return 0


def _run_chat_loop(assistant: ResearchAssistant) -> int:
    print("AI Research Assistant chat started. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            query = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            return 0
        response = assistant.ask(query)
        print()
        print(format_response(response))
        print()


def main(
    argv: Sequence[str] | None = None,
    embedder: LocalEmbedder | None = None,
) -> int:
    """Entry point for `python -m research_assistant.cli`."""
    parser = build_parser()
    args = parser.parse_args(argv)

    settings = load_settings()
    if args.db is not None:
        settings = settings.model_copy(update={"duckdb_path": args.db})

    configure_logging(
        level=settings.log_level,
        secrets=[settings.openrouter_api_key.get_secret_value()],
    )

    with ResearchAssistant(settings=settings, embedder=embedder) as assistant:
        if args.command == "ingest":
            return _print_ingestion_results(assistant, args.path)
        if args.command == "ingest-url":
            result = assistant.ingest_url(args.url)
            suffix = f" | error: {result.error}" if result.error else ""
            print(
                f"{result.source_filename}: {result.status} ({result.chunk_count} chunk(s)){suffix}"
            )
            return 1 if result.status == "failed" else 0
        if args.command == "docs":
            return _print_documents(assistant)
        if args.command == "ask":
            response = assistant.ask(args.query)
            print(format_response(response))
            return 1 if response.query_mode == "error" else 0
        return _run_chat_loop(assistant)


if __name__ == "__main__":
    raise SystemExit(main())
