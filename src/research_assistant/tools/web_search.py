"""Deterministic offline mock web search tool returning structured results."""

import re

from pydantic import ValidationError

from research_assistant.schemas import SearchResult, WebSearchInput, WebSearchOutput

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "at",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "me",
        "of",
        "on",
        "or",
        "tell",
        "the",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "who",
        "why",
        "with",
        "about",
    }
)

_MOCK_FIXTURES: tuple[tuple[frozenset[str], SearchResult], ...] = (
    (
        frozenset({"novadata", "competitor", "revenue", "annual", "sales", "fy2025", "2025"}),
        SearchResult(
            title="NovaData Systems FY2025 Annual Revenue Report",
            snippet=(
                "NovaData Systems reported FY2025 annual sales revenue of $145.0M, "
                "representing 18% year-over-year growth in enterprise analytics."
            ),
            url="https://example.com/reports/novadata-fy2025-revenue",
        ),
    ),
    (
        frozenset({"stratos", "competitor", "revenue", "annual", "sales", "fy2025", "2025", "ai"}),
        SearchResult(
            title="Stratos AI Corp Reports FY2025 Annual Sales of $112.5M",
            snippet=(
                "Competitor benchmark filing: Stratos AI Corp closed FY2025 with "
                "$112.5M in annual revenue across cloud and on-premise deployments."
            ),
            url="https://example.com/reports/stratos-ai-fy2025",
        ),
    ),
    (
        frozenset({"meridian", "competitor", "revenue", "annual", "sales", "fy2025", "2025"}),
        SearchResult(
            title="Meridian Cloud Analytics FY2025 Financial Summary",
            snippet=(
                "Meridian Cloud Analytics achieved $98.0M in FY2025 sales revenue, "
                "trailing larger enterprise analytics competitors by volume."
            ),
            url="https://example.com/reports/meridian-fy2025-summary",
        ),
    ),
    (
        frozenset({"saas", "benchmark", "growth", "competitor", "revenue", "market", "2025"}),
        SearchResult(
            title="Enterprise Analytics & SaaS Revenue Benchmarks 2025",
            snippet=(
                "Mid-market analytics peers averaged 14% to 20% YoY revenue growth "
                "in 2025, with top quartile competitors exceeding $110M in annual sales."
            ),
            url="https://example.com/benchmarks/saas-analytics-2025",
        ),
    ),
    (
        frozenset({"python", "release", "311", "312", "performance", "typing"}),
        SearchResult(
            title="Python 3.11 and 3.12 Release Overview",
            snippet=(
                "Python 3.11 introduced significant speedups and cleaner tracebacks; "
                "Python 3.12 added improved typing syntax and f-string enhancements."
            ),
            url="https://example.com/docs/python-311-312-overview",
        ),
    ),
    (
        frozenset({"duckdb", "database", "analytical", "sql", "embedded", "olap"}),
        SearchResult(
            title="DuckDB Embedded Analytical Database Overview",
            snippet=(
                "DuckDB is an in-process OLAP SQL database built for fast local analytics, "
                "vector operations, and zero-server embedded storage."
            ),
            url="https://example.com/docs/duckdb-overview",
        ),
    ),
    (
        frozenset({"agno", "agent", "framework", "agentos", "tools", "openrouter"}),
        SearchResult(
            title="Agno Multi-Agent Framework and AgentOS Guide",
            snippet=(
                "Agno provides lightweight Python abstractions for building tool-calling "
                "agents, teams, and AgentOS interfaces with OpenRouter models."
            ),
            url="https://example.com/docs/agno-framework-guide",
        ),
    ),
    (
        frozenset({"fastembed", "bge", "embedding", "embeddings", "vector", "rag"}),
        SearchResult(
            title="FastEmbed with BAAI/bge-small-en-v1.5 Embeddings",
            snippet=(
                "FastEmbed generates compact 384-dimensional text embeddings locally "
                "using ONNX Runtime and the BAAI/bge-small-en-v1.5 model."
            ),
            url="https://example.com/docs/fastembed-bge-small",
        ),
    ),
)


def _extract_tokens(text: str) -> set[str]:
    return {
        token
        for token in _TOKEN_PATTERN.findall(text.lower())
        if len(token) >= 2 and token not in _STOPWORDS
    }


def _score_fixture(
    query_tokens: set[str],
    keywords: frozenset[str],
    result: SearchResult,
) -> int:
    title_and_keywords = _extract_tokens(result.title) | keywords
    snippet_tokens = _extract_tokens(result.snippet)
    return 2 * len(query_tokens & title_and_keywords) + len(query_tokens & snippet_tokens)


def search_web(query: str, max_results: int = 3) -> WebSearchOutput:
    """Search the deterministic offline mock index and return matching results only."""
    try:
        validated = WebSearchInput(query=query, max_results=max_results)
    except ValidationError as exc:
        safe_query = query.strip() if isinstance(query, str) else str(query)
        return WebSearchOutput(
            query=safe_query,
            results=[],
            error=f"Invalid search input: {exc.errors()[0]['msg']}",
        )

    query_tokens = _extract_tokens(validated.query)
    if not query_tokens:
        return WebSearchOutput(query=validated.query, results=[], error=None)

    scored: list[tuple[int, int, SearchResult]] = []
    for index, (keywords, result) in enumerate(_MOCK_FIXTURES):
        score = _score_fixture(query_tokens, keywords, result)
        if score > 0:
            scored.append((score, index, result))

    scored.sort(key=lambda item: (-item[0], item[1]))
    top_results = [result for _, _, result in scored[: validated.max_results]]
    return WebSearchOutput(query=validated.query, results=top_results, error=None)


def web_search(query: str, max_results: int = 3) -> str:
    """Search the offline mock web index and return JSON matching `WebSearchOutput`.

    Returns an empty `results` list when no entry matches instead of filler results.
    """
    return search_web(query=query, max_results=max_results).model_dump_json()
