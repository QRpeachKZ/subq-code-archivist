# subq-code-archivist — Technical Specification

## 1. Mission & Hypothesis
**subq-code-archivist** parses an entire code repository into a pure **AST-stripped code context** (source code only: no comments, no `.md`/docs/lockfiles/binaries) and loads it into a **SubQ Savant 1.4** (`subq-savant-1.4`, 4M-token context window) session as a high-precision, zero-chunking **Code-as-Source-of-Truth RAG**.

Because 4M-token prompts would be prohibitively expensive without prefix cache hits, the entire architecture is built around **KV prefix cache maximization**:
- **Empirical SubQ Savant 1.4 cache behavior** (verified live against `https://api.subq.ai/v1`):
  - KV prefix caching operates on **64-token blocks** from token 0 up to the first changed byte/token.
  - Pricing: **$0.10 / 1M uncached input**, **$0.01 / 1M cached input** (10x cheaper), **$0.50 / 1M output** (reasoning tokens count as output).
  - `POST /v1/responses` with `previous_response_id` achieves **~99.8% cache hit** on follow-up turns (`usage.input_tokens_details.cached_tokens`).
  - `POST /v1/chat/completions` reports `usage.prompt_tokens_details.cached_tokens` on matching 64-token prefixes.
  - **API restrictions** (strict):
    - `model`: `subq-savant-1.4` (or `subq-savant-latest`)
    - `temperature`: OMIT (fixed at `1`; any other value returns `400 unsupported_value`)
    - `reasoning_effort` (Chat) / `reasoning: {"effort": ...}` (Responses): `low`, `high`, or `max` (NEVER `none` -> `400`)
    - `max_tokens` (Chat) / `max_output_tokens` (Responses): omit or set `>= 16384` so reasoning does not starve the visible answer (check `finish_reason == "length"` / `status == "incomplete"`).
    - Retry with exponential backoff + jitter on HTTP `429`, `502`, `503`, `504`, `529`.

## 2. Repository Structure (Strict Module Ownership)

```text
subq-code-archivist/
├── SPEC.md
├── LICENSE
├── README.md
├── pyproject.toml
├── src/
│   └── subq_archivist/
│       ├── __init__.py
│       ├── models.py           # Dataclasses / Pydantic models for index, decisions, metrics
│       ├── ast_parser.py       # tree-sitter multi-language AST parser & comment stripper
│       ├── tokenizer.py        # tiktoken token counting & 64-token block alignment math
│       ├── git_churn.py        # Git history & local edit EMA volatility scorer
│       ├── cache_optimizer.py  # Dynamic cache-hit cost-benefit optimizer (KEEP / APPEND_DELTA / REORDER)
│       ├── indexer.py          # Persistent .archivist/ index, blob cache, fast sync before ask
│       ├── subq_client.py      # SubQ Savant 1.4 client (Responses + Chat Completions), session mgmt, retry
│       ├── metrics.py          # JSONL telemetry store, hit-rate & cost-savings analytics
│       ├── simulator.py        # Git commit history cache-hit simulator (4 policies comparison)
│       ├── cli.py              # Typer/Click CLI: index, ask, status, metrics, simulate, benchmark
│       └── benchmark.py        # CodeRAG / RepoQA benchmark runner (Full-Context AST Savant vs BM25 RAG)
├── tests/
│   ├── test_ast_parser.py
│   ├── test_cache_optimizer.py
│   ├── test_indexer.py
│   ├── test_subq_client.py
│   ├── test_simulator.py
│   ├── test_cli.py
│   ├── test_benchmark.py
│   └── test_e2e_live.py        # Real SubQ API E2E tests (run when SUBQ_API_KEY is present)
├── benchmarks/
│   └── results.json            # Real verified benchmark & simulation output
└── web/                        # Static Vite + TypeScript + React app for GitHub Pages (base: './')
    ├── package.json
    ├── vite.config.ts
    ├── index.html
    ├── public/
    │   └── benchmarks.json     # Synced copy of benchmarks/results.json
    ├── src/
    └── tests/                  # Playwright E2E tests
```

## 3. Core Algorithms & Invariants

### 3.1 AST Parser (`ast_parser.py`)
- Uses `tree-sitter` + `tree-sitter-language-pack`.
- Supported languages (at minimum): Python, TypeScript, TSX, JavaScript, JSX, Go, Rust, Java, C, C++, Ruby, PHP, C#, Kotlin, Swift, Bash, SQL.
- **Strictly code-only**:
  - Exclude `.md`, `.mdx`, `.txt`, `.rst`, `.adoc`, `.json` lockfiles (`package-lock.json`, `yarn.lock`, `pnpm-lock.yaml`, `uv.lock`, `Cargo.lock`, `poetry.lock`), images, binaries, minified bundles (`*.min.js`, `*.min.css`), `.git/`, `.archivist/`, `node_modules/`, `.venv/`, `dist/`, `build/`, `__pycache__/`, `target/`, `vendor/`.
  - Respect `.gitignore` via `pathspec`.
  - Allow clean structured config code only if opted-in; default strictly source code files.
- **Comment removal via AST byte ranges**:
  - Collect all AST nodes whose node type is a comment (`comment`, `line_comment`, `block_comment`, `documentation_comment`, `html_comment`, etc. — verified per grammar, NEVER regex-stripping inside string literals!).
  - Optional `strip_docstrings: bool = False` (default False or configurable via `--strip-docstrings`, since docstrings are Python AST `expression_statement > string` nodes).
  - Excise comment byte spans from UTF-8 bytes safely, collapse >2 consecutive blank lines, trim trailing whitespace.
  - Extract AST symbol table (`classes`, `functions`, `methods`, `interfaces`, `structs`, `imports`) with line numbers for local index & grounding.

### 3.2 Persistent Index (`indexer.py`)
- Stored in `<repo>/.archivist/`:
  - `index.json`: versioned index with file records (`path`, `language`, `raw_sha256`, `code_sha256`, `raw_tokens`, `stripped_tokens`, `mtime_ns`, `size`, `symbols`, `commit_count`, `last_commit_ts`, `local_edit_ema`, `volatility_score`), `ordered_paths`, `delta_queue` (list of superseding delta entries), `base_layout_hash`, `session` (`endpoint`, `conversation_id`, `last_response_id`, `base_sent_hash`, `turn_count`).
  - `blobs/<code_sha256>.txt`: cached stripped code so unchanged files skip AST re-parsing.
  - `metrics.jsonl`: append-only query & cache-hit telemetry.
- **`sync_index()`** runs automatically BEFORE every `cli ask` ("сверка индекса перед ответом"):
  - Fast-checks `(mtime_ns, size)` then verifies `raw_sha256` on changed candidates.
  - Parses only added/modified files via AST; marks removed files; updates `local_edit_ema` for edited files.

### 3.3 Dynamic Cache-Hit Optimizer (`cache_optimizer.py`)
- Constants:
  - `CACHE_BLOCK_SIZE = 64` tokens
  - `UNCACHED_INPUT_PRICE_PER_M = 0.10`
  - `CACHED_INPUT_PRICE_PER_M = 0.01`
  - `OUTPUT_PRICE_PER_M = 0.50`
  - `MAX_CONTEXT_TOKENS = 4_000_000`
  - `DEFAULT_SOFT_BUDGET = 3_850_000`
- **Volatility Score**:
  - `volatility(f) = w_freq * log1p(commit_count) + w_recency * exp(-age_days / 30.0) + w_local * local_edit_ema`
  - Ideal static layout: sorted ascending by `(volatility(f), path)` — **coldest/stable files at HEAD, hottest/volatile files at TAIL**.
- **Exact 64-token Prefix Survival Calculation**:
  - Given `old_layout: list[FileSlot]` and `new_layout: list[FileSlot]`, scan from index 0 while `old.path == new.path and old.code_sha256 == new.code_sha256`.
  - `preserved_tokens = (sum_matching_prefix_tokens // 64) * 64`
  - `immediate_miss_tokens = total_new_tokens - preserved_tokens`
- **Expected Future Miss Over Horizon `H`** (default `H = 8` edits):
  - Normalize file edit probabilities `p_i = (volatility_i + eps) / sum(volatility + eps)`.
  - For a layout `L`, if file at index `i` is edited, tokens from `i` to `N-1` miss cache:
    `E_miss_per_edit(L) = sum_i p_i * (total_tokens - floor(prefix_before(i, L) / 64) * 64)`
  - Total expected miss cost of a layout transition:
    `cost(action) = immediate_miss_tokens + H * E_miss_per_edit(resulting_layout)`
- **Three Candidate Actions**:
  1. `NO_CHANGE`: 0 files changed since last sync -> reuse session / exact prefix (**~99% cache hit**).
  2. `KEEP_ORDER`: Update modified files in-place at their current index, remove deleted, append added files at TAIL.
  3. `APPEND_DELTA`: Freeze base prefix 100% untouched, append compact `[DELTA UPDATE]` block at TAIL (superseding modified/deleted files). Allowed when `delta_tokens / base_tokens <= max_delta_ratio` (default `0.15`) and `len(delta_queue) <= max_delta_count` (default `12`). Immediate miss = `delta_tokens` only!
  4. `REORDER`: Re-sort full codebase by updated volatility (Cold -> Hot) and compact all deltas.
- **Decision Rule (Core Guarantee)**:
  - Evaluate `KEEP_ORDER`, `APPEND_DELTA` (if eligible), and `REORDER`.
  - Pick the candidate with the **lowest total miss cost** (with tie-breaking preference: `NO_CHANGE` > `APPEND_DELTA` > `KEEP_ORDER` > `REORDER`).
  - Explicitly enforce: if `REORDER` causes more total cache-miss than `KEEP_ORDER` (or `APPEND_DELTA`), **DO NOT REORDER**; record exact predicted miss tokens for all candidates in `OptimizationDecision`.

### 3.4 CLI Commands (`cli.py`)
- Entry point: `subq-archivist` (and `archivist` alias)
- `archivist index [PATH] [--strip-docstrings] [--max-tokens 3850000] [--json]`
- `archivist ask "QUESTION" [--repo PATH] [--endpoint responses|chat] [--effort low|high|max] [--strategy auto|keep|delta|reorder] [--model subq-savant-1.4] [--json]`
  - Always reconciles index BEFORE sending to SubQ Savant 1.4.
  - Prints answer + structured metrics footer (`strategy`, `changed_files`, `prompt_tokens`, `cached_tokens`, `cache_hit_pct`, `predicted_hit_pct`, `reasoning_tokens`, `latency_ms`, `cost_usd`, `saved_usd`).
- `archivist status [PATH] [--json]`
- `archivist metrics [PATH] [--limit 20] [--json]`
- `archivist simulate [PATH] [--commits 50] [--horizon 8] [--json] [--out FILE]`
  - Replays real git commit history to benchmark 4 context-ordering policies (`alphabetical`, `naive_recency_reorder`, `static_churn`, `dynamic_cache_aware`).
- `archivist benchmark ...`
  - Runs CodeRAG / RepoQA evaluation comparing Full-Context AST Archivist (SubQ Savant 1.4) vs BM25 Chunked RAG baseline.

### 3.5 Web App (`web/`, GitHub Pages static build)
- Vite + React + TypeScript, `base: './'`, zero backend required.
- 3 core interactive views:
  1. **Playground**: Load any public GitHub repo (via GitHub API) or local files -> AST/regex browser code-only comment stripper -> Cold-to-Hot layout visualizer -> Live Q&A against SubQ Savant 1.4 with BYOK `SUBQ_API_KEY` in `localStorage` (plus offline Demo mode with real recorded traces) -> real-time cache-hit & cost savings HUD.
  2. **Cache-Hit Simulator**: Interactive 64-token KV prefix visualizer + real git-history replay from benchmarked repos + click-to-edit any file (head/mid/tail) to see `KEEP_ORDER` vs `APPEND_DELTA` vs `REORDER` math live.
  3. **CodeRAG Benchmark Lab**: Displays verified real results from `public/benchmarks.json` (RepoQA & CodeRAG-Bench repos, accuracy Full-Context AST vs BM25 RAG, comment-stripping token compression, real SubQ Savant 1.4 `cached_tokens` telemetry, git-history cache-hit comparison).
