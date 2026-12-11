# subq-code-archivist

**AST-stripped, cache-hit-aware full-codebase CodeRAG for [SubQ Savant 1.4](https://docs.subq.ai) (4M-token context window).**

**Live Web Explorer & Benchmark Lab:** https://qrpeachkz.github.io/subq-code-archivist/

---

## Core Idea & Hypothesis

SubQ Savant 1.4 accepts up to **4,000,000 tokens** in a single request and discounts **KV-cached input tokens by 10×** ($0.01 / 1M cached vs $0.10 / 1M uncached). Instead of fragmenting a codebase into lossy vector/BM25 chunks, `subq-code-archivist`:

1. **Parses the repository via `tree-sitter` AST** across 17 languages (Python, TypeScript/TSX, JavaScript/JSX, Go, Rust, Java, C, C++, Ruby, PHP, C#, Kotlin, Swift, Bash, SQL) — stripping all comments, excluding `.md`/docs/lockfiles/binaries, and keeping **pure source code as the source of truth**.
2. **Orders files Cold → Hot** using git commit churn + local edit EMA: rarely changed core files go at **HEAD** (token 0), actively edited files go at **TAIL**.
3. **Optimizes dynamically around SubQ's 64-token KV prefix cache**: before every `archivist ask`, it reconciles the local `.archivist/` index and evaluates `NO_CHANGE`, `KEEP_ORDER`, `APPEND_DELTA` (freezing the base prefix 100% and appending a superseding `[DELTA UPDATE]` block at TAIL), and `REORDER` over an edit horizon $H$. **It never applies a reorder when the immediate prefix-invalidation cost plus expected future misses exceeds keeping the current layout.**

---

## Verified Benchmark Results (SubQ Savant 1.4)

All numbers below are from live runs recorded in [`benchmarks/results.json`](benchmarks/results.json) via [`benchmarks/run_repoqa_eval.py`](benchmarks/run_repoqa_eval.py).

### 1. EvalPlus RepoQA — Full-Context AST Archivist vs BM25 Chunked RAG (50 tasks, 5 languages)

Both methods ran on the exact same model (`subq-savant-1.4`, `effort=low`) across 5 official [EvalPlus RepoQA](https://github.com/evalplus/repoqa) repositories (10 needle-function tasks per repo):

| Repository | Language | Raw → AST Tokens | Comments Saved | Full-Context AST Accuracy | BM25 Chunked RAG (top-5) | Session Cache Hit % | Avg Latency (Full) |
|---|---|---:|---:|---:|---:|---:|---:|
| `psf/black` | Python | 99,823 → 88,458 | -11.4% | **100% (10/10)** | 40% (4/10) | **99.75%** | 1.16 s |
| `axios/axios` | TypeScript | 30,159 → 23,523 | -22.0% | **90% (9/10)** | 40% (4/10) | **99.06%** | 2.13 s |
| `junegunn/fzf` | Go | 160,847 → 140,888 | -12.4% | **100% (10/10)** | 30% (3/10) | **89.90%** | 12.77 s |
| `rust-bakery/nom` | Rust | 197,830 → 123,172 | -37.7% | **80% (8/10)** | 20% (2/10) | **99.68%** | 6.29 s |
| `google/gson` | Java | 150,123 → 75,886 | -49.5% | **90% (9/10)** | 40% (4/10) | **99.72%** | 1.95 s |
| **Total / Aggregate** | **5 langs** | **638,782 → 451,927** | **-29.3%** | **92.0% (46/50)** | **34.0% (17/50)** | **96.63%** | **4.86 s** |

- **+58.0 pp accuracy gain** over BM25 Chunked RAG (BM25 file retrieval recall was 58.0%).
- Across **4,977,079** total prompt tokens, **4,809,344 (96.63%)** were served from SubQ Savant 1.4's prefix cache — cutting estimated input+output cost from **$0.501** to **$0.068** (**86.4% cheaper**).

### 2. Live 4-Turn Prefix Cache Lifecycle (`psf/requests`, ~91K tokens)

| Turn | Strategy | Prompt Tokens | Cached Tokens | Cache Hit % | Latency | Est. Cost |
|---|---|---:|---:|---:|---:|---:|
| Turn 1 | Cold `FULL_SEND` | 91,226 | 0 | 0.00% | 2,090 ms | $0.00915 |
| Turn 2 | `NO_CHANGE` (`previous_response_id`) | 91,298 | **91,264** | **99.96%** | **694 ms** | **$0.00093** |
| Turn 3 | File edit via `APPEND_DELTA` (base frozen) | 91,405 | **91,264** | **99.85%** | **729 ms** | **$0.00094** |
| Turn 4 | HEAD file edited in-place (prefix broken) | 91,173 | 0 | 0.00% | 8,124 ms | $0.00934 |

### 3. Real Git-History Cache-Hit Simulation (250 commits = 50 commits × 5 repos)

Replayed 50 real commits each on `psf/black`, `psf/requests`, `axios/axios`, `junegunn/fzf`, and `rust-bakery/nom` with exact 64-token KV prefix block math ($H = 8$):

| Policy | Aggregate Cache Hit % | Total Miss Tokens | Est. Input Cost | Saved vs Uncached |
|---|---:|---:|---:|---:|
| Alphabetical | 77.28% | 30,645,086 | $4.11 | $9.38 |
| Naive Recency Reorder | 82.21% | 23,993,118 | $3.51 | $9.98 |
| Static Churn Order | 88.07% | 16,093,470 | $2.80 | $10.69 |
| **Dynamic Cache-Aware** | **91.37%** | **11,861,869** | **$2.44** | **$11.30** |

> On `rust-bakery/nom`, **Naive Recency Reorder actually performed worse than Alphabetical** (`68.88%` vs `71.41%`) because blindly re-sorting on every commit broke the prefix 27 times — directly validating the dynamic cost-benefit reorder guard (`88.01%` hit).

---

## Quick Start (CLI)

Requires Python 3.10+ and a [SubQ API key](https://console.subq.ai/api-keys).

```bash
git clone https://github.com/QRpeachKZ/subq-code-archivist.git
cd subq-code-archivist
uv venv .venv && uv pip install -e ".[dev]"

export SUBQ_API_KEY="your_subq_api_key"

# 1. Index a repository (AST comment-stripped, Cold -> Hot layout saved in .archivist/)
.venv/bin/archivist index /path/to/repo

# 2. Ask questions — automatically syncs index before answering & logs cache telemetry
.venv/bin/archivist ask "Where is HTTP redirect handling implemented?" --repo /path/to/repo

# 3. Inspect cumulative cache-hit metrics and $ saved
.venv/bin/archivist metrics /path/to/repo

# 4. Replay real git commit history to compare all 4 context-ordering policies
.venv/bin/archivist simulate /path/to/repo --commits 50
```

CLI commands:
- `archivist index [PATH]` — AST-parse source files, strip comments/docs, compute git churn, save `.archivist/index.json` + blob cache.
- `archivist ask "QUESTION"` — reconcile index before answering, run dynamic cache optimizer (`NO_CHANGE` / `APPEND_DELTA` / `KEEP_ORDER` / `REORDER`), query SubQ Savant 1.4, and record `cached_tokens` telemetry.
- `archivist status [PATH]` — show index health, 4M token utilization, active delta queue, and session state.
- `archivist metrics [PATH]` — aggregate cache-hit %, cached tokens, spend, and savings by strategy.
- `archivist simulate [PATH]` — replay git commits across `alphabetical`, `naive_recency_reorder`, `static_churn`, and `dynamic_cache_aware`.
- `archivist benchmark [PATH]` — compare Full-Context AST vs BM25 Chunked RAG on any JSON question set.

---

## Web Explorer (GitHub Pages)

The static web app in [`web/`](web/) is published at **https://qrpeachkz.github.io/subq-code-archivist/** with zero backend:

1. **Live Playground (BYOK + Demo)** — load any public GitHub repo (`owner/repo`), drop local files, or use the built-in demo; strips comments client-side, displays Cold→Hot layout & 4M gauge, and queries SubQ Savant 1.4 directly from your browser using a key stored only in `localStorage`.
2. **Interactive Cache-Hit & Reorder Simulator** — click any file block (HEAD / middle / TAIL) or replay git history to watch the 64-token prefix survival bar and cost-benefit decision (`KEEP_ORDER` vs `APPEND_DELTA` vs `REORDER`) update live.
3. **CodeRAG Benchmark Lab** — explores the verified [`benchmarks.json`](web/public/benchmarks.json) results.

---

## Development & Tests

```bash
# Python unit + integration tests (73 offline + 1 live SubQ Savant 1.4 E2E when SUBQ_API_KEY is set)
.venv/bin/pytest -v

# Web unit tests, production build, and Playwright E2E
cd web
npm install
npm run test
npm run build
npm run test:e2e
```

## License

MIT
