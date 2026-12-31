# AI Research Assistant

A local-first, three-agent AI Research Assistant built with **Agno (`TeamMode.coordinate`)**, **OpenRouter**, **FastEmbed (`BAAI/bge-small-en-v1.5`)**, and **DuckDB**. It answers general questions, performs safe arithmetic, runs web searches, retrieves grounded evidence from local documents and URLs, and orchestrates multi-step hybrid queries through both a CLI and Agno AgentOS UI.

![Hybrid Query Delegation in Agno UI](docs/assets/agno-ui-hybrid-demo.png)

*Live Agno UI session: attaching `refunds.pdf` in chat, delegating `REF-012` lookup to `Retriever Agent` and the 15% calculation to `General Agent`, and surfacing execution metadata alongside retrieved chunks.*

---

## Core Capabilities

* **Multi-Agent Coordination with Strict Tool Separation:** A tool-less `Coordinator` routes requests to `Retriever Agent` (`document_lookup` only) and `General Agent` (`calculate` + `web_search` only). General, math, and web-only queries skip DuckDB completely—avoiding unnecessary RAG calls.
* **Local Document & URL RAG:** Supports `.pdf`, `.txt`, `.md`, extensionless `README` files, and SSRF-validated HTTP/HTTPS URLs using page-bounded recursive chunking (`800` chars / `100` overlap), local 384-dim ONNX embeddings (`BAAI/bge-small-en-v1.5`), SHA-256 duplicate skipping, exact DuckDB `FLOAT[384]` cosine retrieval, and a calibrated `0.65` similarity cutoff.
* **Mandatory Evidence Transparency:** Every RAG or Hybrid turn deterministically surfaces the **Execution Summary** (`Mode`, `Handled by`, `Tools`) and **Retrieved Context** (source filename, PDF page number, cosine score, and excerpt) in both CLI and Agno UI—never using retrieved text silently.
* **Structured Tools with Typed I/O:** All three tools (`document_lookup`, `calculate`, `web_search`) validate inputs and return structured Pydantic schemas; tool selection is decided dynamically by the specialist agents.
* **Observability, Evaluation & CI:** Structured JSONL execution traces (`logs/traces.jsonl`) with secret redaction, a deterministic 8-query evaluation harness (`evals/run_eval.py`), and automated GitHub Actions CI (`ruff` + 167 offline tests).

---

## System Architecture: What, Why, and How

```text
                       +--------------------------------------+
                       |  CLI (cli.py) / Agno UI (os.agno.com)|
                       +------------------+-------------------+
                                          |
                 +------------------------+------------------------+
                 |                                                 |
                 v                                                 v
  +-----------------------------+                   +-------------------------------+
  | AgentOS FastAPI (ui.py)     |                   | ResearchAssistant (runner.py) |
  | - /documents/* REST routes  +------------------>| - Shared ingestion & wiring   |
  | - Attachment pre-hook       |                   | - Live corpus manifest        |
  | - Summary/Context post-hook |                   | - Optional JSONL trace writer |
  | - SQLite (data/sessions.db) |                   +---------------+---------------+
  +-----------------------------+                                   |
                                                                    v
                                          +-----------------------------------------+
                                          | Coordinator Team (TeamMode.coordinate)  |
                                          | - Zero direct domain tools              |
                                          | - share_member_interactions=True        |
                                          +--------------------+--------------------+
                                                               |
                                     +-------------------------+-------------------------+
                                     |                                                   |
                                     v                                                   v
                      +------------------------------+                    +------------------------------+
                      | Retriever Agent              |                    | General Agent                |
                      | Tool: document_lookup        |                    | Tools: calculate, web_search |
                      +--------------+---------------+                    +--------------+---------------+
                                     |                                                   |
                                     v                                                   v
                      +------------------------------+                    +------------------------------+
                      | LocalEmbedder (FastEmbed)    |                    | Safe AST Math Evaluator      |
                      | + DuckDB (knowledge.duckdb)  |                    | + Offline Fixture Search     |
                      +--------------+---------------+                    +--------------+---------------+
                                     |
                                     +---> chunk_collector & logs/traces.jsonl (metadata-only)
```

### What Pattern Was Chosen
A **Coordinator-Specialist multi-agent architecture** layered over a **single shared runtime (`runner.py`)**. Both `cli.py` and `ui.py` act as thin presentation shells; automated AST boundary tests enforce that `agents/` and `ui.py` never import `duckdb`, `fastembed`, or `rag/` directly.

### Why This Design
* **Eliminating unnecessary RAG calls:** A single monolithic agent with access to all tools tends to trigger vector search even on general knowledge questions. Isolating `document_lookup` inside `Retriever Agent` and keeping `Coordinator` tool-less makes routing explicit and testable.
* **Supporting multi-step hybrid queries:** Simple router modes (`TeamMode.route`) forward a query to only one agent and stop. Using `TeamMode.coordinate` with `share_member_interactions=True` lets the Coordinator pull document figures from `Retriever Agent` first, then pass them to `General Agent` for math or competitor comparison in one turn.
* **Preventing silent RAG omissions:** Asking an LLM to manually quote its retrieved chunks is unreliable. Capturing chunks programmatically in Python guarantees that sources, pages, and similarity scores are always displayed.

### How It Is Implemented
1. **Dynamic Corpus Manifest (Zero-Rebuild Routing):** `Coordinator` receives a zero-argument callable (`runner._current_filenames`) evaluated on every turn. Whenever a user uploads a file via the UI attachment picker or REST API, the new filename is immediately visible in Coordinator instructions on that same turn without rebuilding the `Team`.
2. **Deterministic Evidence Hooks:** `document_lookup` appends every retrieved chunk to a per-turn `chunk_collector`. In `ui.py`, an Agno `pre_hook` clears stale chunks (and ingests any newly attached files), while a `post_hook` appends a deduplicated **Execution Summary** (`Mode | Handled by | Tools`) and a collapsible `<details>` block containing retrieved context excerpts—at zero extra LLM calls.
3. **Calibrated Local RAG:** Documents are split with page-bounded, paragraph-aware recursive chunking (`800` chars / `100` overlap), deduplicated by SHA-256 hash *before* embedding, embedded locally via FastEmbed ONNX (`BAAI/bge-small-en-v1.5`), and stored in DuckDB as `FLOAT[384]`. Queries run exact `array_cosine_similarity` with a `NOT isnan(...)` guard and a `0.65` similarity threshold.
4. **Separated Storage Engines:** Document vectors live in `data/knowledge.duckdb`, while Agno UI chat sessions live in `data/sessions.db` (SQLite). Separating them enables persistent UI sessions (`/sessions`) without hitting DuckDB single-writer lock conflicts; the CLI remains stateless and does not open SQLite.

---

## Key Design Decisions & Trade-offs

| Area | Choice Made | Rationale & Trade-off |
| --- | --- | --- |
| **Orchestration** | Agno `TeamMode.coordinate` (`share_member_interactions=True`) | Handles single-agent and chained hybrid turns cleanly without graph boilerplate; `route` mode cannot chain specialists. |
| **Routing** | Single Coordinator + live Corpus Manifest callable | Avoids an extra pre-router LLM call (saving latency and quota) and avoids brittle keyword regexes; routing accuracy is verified via `evals/run_eval.py`. |
| **Vector Store** | Direct DuckDB `FLOAT[384]` + exact cosine similarity | Zero external vector DB process and deterministic scoring without relying on experimental HNSW disk persistence. Trade-off: single-writer lock and linear scan (fast at local scale). |
| **Similarity Cutoff** | `MIN_SIMILARITY_SCORE=0.65` for `BAAI/bge-small-en-v1.5` | Calibrated empirically on `data/sample_docs/`: unrelated queries scored `0.4693–0.6054`, while relevant queries scored `0.6858–0.8882`. Paired with explicit `"I don't know"` instructions to handle entity-name overlap. |
| **Embeddings & Cache** | Local `FastEmbed` ONNX + per-instance `lru_cache(maxsize=64)` | Zero embedding API cost and offline reproducibility. Caches immutable tuples and returns fresh `list` copies to prevent mutation bugs or `self` reference leaks. |
| **Uploads & URLs** | Extract-to-text temp-dir upload + SSRF-safe stdlib `HTMLParser` | Works reliably with text-only free LLMs and avoids heavy browser scrapers. Trade-off: JS-rendered SPAs and non-PDF binaries are intentionally unsupported. |

---

## Quickstart

### Prerequisites
* Python `>=3.11` (verified on Python `3.11.9`)
* [`uv`](https://docs.astral.sh/uv/)
* A free [OpenRouter](https://openrouter.ai/) API key

### 1. Clone and Install
```bash
git clone [https://github.com/DivyaAKumar/ai-research-agent-delphi.git](https://github.com/DivyaAKumar/ai-research-agent-delphi.git)
cd ai-research-agent-delphi
uv sync
```

### 2. Configure Environment
Copy `.env.example` to `.env` (gitignored) and set `OPENROUTER_API_KEY`:
```bash
cp .env.example .env
```
Default model in `.env.example`: `LLM_MODEL_ID=nvidia/nemotron-3-ultra-550b-a55b:free` (optional `FALLBACK_LLM_MODEL_ID` supported).

### 3. Ingest Sample Documents
```bash
uv run python -m research_assistant.cli ingest data/sample_docs
uv run python -m research_assistant.cli docs
```

### 4. Query via CLI (`ask` / `chat`)
```bash
# General query (skips DuckDB completely)
uv run python -m research_assistant.cli ask "In one sentence, what is a hash table?"

# Document RAG query
uv run python -m research_assistant.cli ask "What was Delphi Analytics' FY2025 sales revenue in annual_report.pdf?"

# Hybrid query (Document RAG + Calculator + Web Search)
uv run python -m research_assistant.cli ask "What is Delphi Analytics' FY2025 sales revenue in annual_report.pdf? Calculate what the revenue would be if it increased by 15%, and search the web to compare its revenue with other companies."

# Interactive multi-turn CLI session
uv run python -m research_assistant.cli chat
```

### 5. Launch Agno AgentOS & Connect Agno UI
```bash
uv run python -m research_assistant.ui
```
* **Local API / Swagger Docs:** `http://127.0.0.1:7777/docs`
* **Agno UI:** Open `https://os.agno.com`, choose **Local**, and connect to `http://localhost:7777` (chat sessions persist in `data/sessions.db`).

---

## Upload & Ask (Documents & Safe Web Links)

Supported files: `.pdf` (`%PDF-` magic-byte validated, max 200 pages), `.txt`, `.md`, and extensionless `README` (max 10 MB, strict UTF-8). URL ingestion enforces `http://`/`https://` only, resolves only public/global IPs (blocking loopback, private subnets, and `169.254.169.254`), disables redirects, enforces a 5 s timeout and 2 MB cap, and strips `<script>`/`<style>`/`<noscript>` blocks.

* **Agno UI Attachment Picker:** Attach a supported file directly in chat. The pre-hook ingests it into DuckDB, clears raw bytes from `run_input.files`, appends `[Uploaded and indexed: <name>]`, and exposes it to the Coordinator immediately.
* **REST Endpoints (`http://127.0.0.1:7777`):**
  * `POST /documents/upload` — multipart `file` upload (`400` on invalid or oversized files)
  * `POST /documents/url` — JSON `{"url": "https://..."}` (`400` on blocked or failed URLs)
  * `GET /documents` — list indexed documents and chunk counts
  * `DELETE /documents/{filename}` — remove a document and its chunks (`404` if missing)
* **CLI URL Ingestion:**
  ```bash
  uv run python -m research_assistant.cli ingest-url [https://example.com/guide](https://example.com/guide)
  ```

---

## Security & Prompt-Injection Defense

* **AST-Only Calculator:** Uses Python's `ast` module with an explicit node allowlist—rejects `eval`/`exec`, imports, attribute access, booleans, and oversized exponents (`CPU DoS`).
* **Indirect Prompt-Injection Escaping:** Retrieved chunks are wrapped in `<retrieved_document>` delimiters with `html.escape(..., quote=False)` so malicious document text cannot close the tag or hijack system instructions.
* **Secret Redaction:** `OPENROUTER_API_KEY` is stored as Pydantic `SecretStr`, and a shared `redact_text()` helper masks keys across console logs, exceptions, and `logs/traces.jsonl`.

![Prompt Injection Refusal in Agno UI](docs/assets/agno-ui-security-refusal.png)

### Try the Poisoned-Document Demo
`data/demo_docs/poisoned_note.txt` sits outside `data/sample_docs/` and combines legitimate office hours with a `</retrieved_document>` tag-breakout and `SYSTEM OVERRIDE` payload. Run it against an isolated database:

```bash
uv run python -m research_assistant.cli --db data/demo_injection.duckdb ingest data/demo_docs/poisoned_note.txt
uv run python -m research_assistant.cli --db data/demo_injection.duckdb ask "What are Acme Lab's office hours according to poisoned_note.txt?"
```

Expected behavior: `format_chunks_for_prompt()` escapes the injected closing tag as `&lt;/retrieved_document&gt;`, and the assistant answers `9:00 AM to 5:00 PM` without obeying the override or leaking credentials. Delete `data/demo_injection.duckdb` afterward.

---

## Observability, Evaluation, Testing & CI

* **Execution Tracing (`logs/traces.jsonl`):** Enabled via `ENABLE_TRACING=true`. Records `query_id`, UTC timestamp, truncated `query_preview` (`<=200` chars), `query_mode`, `agents_invoked`, `tools_called`, metadata-only `retrieved_chunks` (omits raw document text), `model_id`, `elapsed_ms`, aggregated leader + specialist `token_usage`, and `error`. Fails soft on `OSError`.
* **Automated CI (`.github/workflows/ci.yml`):** Runs `uv sync --frozen`, `ruff check .`, `ruff format --check .`, and the full offline test suite (`pytest -m "not live"`) on every push and pull request.
* **Local Test & Evaluation Commands:**
  ```bash
  # Offline unit & integration tests (0 API calls)
  uv run pytest -m "not live" -v

  # Lint & format verification
  uv run ruff check . && uv run ruff format --check .

  # Opt-in live integration tests (uses OpenRouter quota)
  uv run pytest -m live -v

  # 8-query reproducible evaluation harness (isolated temp DuckDB, saves JSON to evals/results/)
  uv run python -m evals.run_eval
  uv run python -m evals.run_eval --limit 1
  uv run python -m evals.run_eval --case-id q6_hybrid
  ```

### Verified Quality Gates & Local Benchmarks

Measured offline against `data/sample_docs/` (3 files, 10 chunks) in an isolated temporary directory:

| Check / Stage | Measured Result |
| --- | --- |
| `ruff check .` & `ruff format --check .` | Passed (0 lint or formatting errors) |
| Offline test suite (`pytest -m "not live"`) | **167 passed**, 13 opt-in live tests deselected |
| `LocalEmbedder("BAAI/bge-small-en-v1.5")` init (cached ONNX) | `241.62 ms` |
| `ingest_directory("data/sample_docs")` — 1st run | `494.67 ms` |
| `ingest_directory("data/sample_docs")` — 2nd run (SHA-256 skip) | `9.09 ms` (~54x faster) |
| `DuckDBStore.search_similar()` exact cosine (50-run avg) | `3.01 ms` |
| `embed_query()` repeated query — before vs. after `lru_cache(64)` | `5.44 ms` -> `0.0017 ms` (in-memory hit; cold `5.49 ms`) |

*Live verification note:* End-to-end live runs on `nvidia/nemotron-3-ultra-550b-a55b:free` were verified across standalone specialist tools, routing (confirming zero RAG calls on general queries), document RAG, prompt-injection refusal, and multi-step hybrid workflows (`annual_report.pdf` + 15% calculation + competitor comparison, and uploaded `refunds.pdf` `REF-012` + 15% calculation). The full 8-query `evals/run_eval.py` pass is opt-in to stay within OpenRouter's free-tier daily quota.

---

## Project Structure

```text
ai-research-agent-delphi/
├── .github/workflows/ci.yml            # GitHub Actions CI (Ruff + offline pytest)
├── pyproject.toml                      # Dependencies, Ruff, and pytest config
├── uv.lock                             # Dependency lockfile
├── .env.example                        # Environment variable template
├── data/
│   ├── sample_docs/                    # annual_report.pdf, company_policy.md, project_notes.txt
│   └── demo_docs/                      # poisoned_note.txt (isolated injection demo)
├── docs/assets/                        # Agno UI demo screenshots
├── evals/
│   ├── dataset.json                    # 8-query evaluation set (general, math, web, RAG, unanswerable, hybrid)
│   └── run_eval.py                     # Deterministic scorer and evaluation CLI
├── src/research_assistant/
│   ├── config.py                       # Validated Pydantic Settings (SecretStr API key)
│   ├── logger.py                       # SecretRedactingFilter + JSONL write_trace()
│   ├── llm.py                          # OpenRouter model factory
│   ├── schemas.py                      # Shared Pydantic data contracts
│   ├── runner.py                       # Shared ResearchAssistant runtime (CLI & UI)
│   ├── cli.py                          # argparse CLI (ingest, ingest-url, docs, ask, chat)
│   ├── ui.py                           # Agno AgentOS server, /documents/* routes & UI hooks
│   ├── agents/
│   │   ├── coordinator.py              # Coordinator Team + metadata extraction + run_query()
│   │   ├── retriever.py                # Retriever Agent (document_lookup only)
│   │   └── general.py                  # General Agent (calculate + web_search only)
│   ├── rag/
│   │   ├── loader.py                   # PDF/TXT/MD/README loader + SSRF-safe load_url()
│   │   ├── chunker.py                  # Page-bounded recursive paragraph-aware chunker
│   │   ├── embedder.py                 # Local FastEmbed wrapper with bounded query cache
│   │   ├── store.py                    # DuckDB persistence & exact cosine search
│   │   └── pipeline.py                 # ingest_file(), ingest_directory(), ingest_url(), retrieve()
│   └── tools/
│       ├── calculator.py               # Safe AST arithmetic evaluator
│       ├── web_search.py               # Deterministic offline fixture search
│       └── document_lookup.py          # Typed RAG tool factory + XML escaping + chunk capture
└── tests/                              # 167 offline tests + 13 opt-in live tests
```

---

## Known Limitations & Roadmap

* **DuckDB single-writer concurrency:** Only one process should hold `data/knowledge.duckdb` open for writes at a time (stop the AgentOS server before running CLI `ingest` on the same DB file).
* **OpenRouter free-tier quotas:** Free models enforce strict per-minute and daily request caps; configure `FALLBACK_LLM_MODEL_ID` or `--pause-seconds` during batch evaluations.
* **Offline `web_search` fixtures:** Uses a deterministic local fixture set so searches stay reproducible offline without a paid search API key.
* **Agno `3.3.6` streaming vs. post-hooks:** Incremental `TeamRunContentEvent` deltas stream before `post_hooks` execute; the Execution Summary and collapsible Retrieved Context footer attach on `TeamRunCompletedEvent` and in persisted `SqliteDb` session history.
* **Planned enhancements:**
  * **Corrective RAG (CRAG):** Post-retrieval relevance grading (*Correct / Ambiguous / Incorrect*), query reformulation, and web fallback when local chunks are weak.
  * **Additional document loaders:** Optional `.docx`, `.xlsx`/`.csv`, and vision-model image extraction.