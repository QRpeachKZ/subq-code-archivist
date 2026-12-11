import { parseRawEntries, type ParseResult } from './files';
import type { RawEntry } from './types';

// Built-in offline demo codebase. Includes comment-heavy files whose string
// literals contain `//` / `#` traps, plus non-code entries (README, lockfile,
// image, minified bundle) that the code-only filter must exclude.
export const DEMO_ENTRIES: RawEntry[] = [
  {
    path: 'src/config/constants.ts',
    volatility: 0.05,
    content: `// Cold/stable configuration: prices and endpoints rarely change.
// Editing anything in this file invalidates the cache from token zero,
// which is exactly why it lives at the HEAD of the prefix.
export const CACHE_BLOCK_SIZE = 64;
export const UNCACHED_INPUT_PRICE_PER_M = 0.1; // dollars per 1M tokens
export const CACHED_INPUT_PRICE_PER_M = 0.01; // 10x cheaper on a prefix hit
export const RESPONSES_URL = "https://api.subq.ai/v1//responses";
export const CHAT_URL = 'https://api.subq.ai/v1/chat/completions';

/* Block comments like this one cost real tokens when they survive
   the trip into the prompt, so the stripper removes them — but it
   must never touch the "//" inside the URL strings above. */
export const MAX_CONTEXT_TOKENS = 4_000_000;
export const DEFAULT_SOFT_BUDGET = 3_850_000;
export const DEFAULT_HORIZON = 8;

export function inputCostUsd(promptTokens: number, cachedTokens: number): number {
  const uncached = Math.max(0, promptTokens - cachedTokens);
  return uncached * (UNCACHED_INPUT_PRICE_PER_M / 1_000_000)
    + cachedTokens * (CACHED_INPUT_PRICE_PER_M / 1_000_000);
}
`,
  },
  {
    path: 'src/core/tokenizer.ts',
    volatility: 0.18,
    content: `// 64-token block alignment: KV prefix caching only reuses whole
// blocks, so every preserved-prefix calculation floors to 64.
/**
 * Counts tokens the cheap browser way (~4 chars/token). The Python
 * implementation uses tiktoken; the math that matters — floor to a
 * whole number of 64-token blocks — is identical in both.
 */
export function floorToBlock(tokens: number, blockSize = 64): number {
  return Math.floor(tokens / blockSize) * blockSize;
}

// A trailing partial block is never cached: 65 tokens preserve 64.
export function preservedPrefixTokens(matchedTokens: number): number {
  return floorToBlock(matchedTokens);
}

export function estimateTokens(text: string): number {
  if (!text.trim()) return 0;
  return Math.max(1, Math.ceil(text.length / 4));
}
`,
  },
  {
    path: 'src/core/cache_optimizer.ts',
    volatility: 0.3,
    content: `// Dynamic cache-aware optimizer: KEEP_ORDER vs APPEND_DELTA vs REORDER.
// The golden rule — REORDER is rejected whenever re-sorting would burn
// more cache-miss tokens than keeping the current order.
export type Action = "KEEP_ORDER" | "APPEND_DELTA" | "REORDER";

export interface Candidate {
  action: Action;
  immediateMissTokens: number;
  expectedFutureMissTokens: number; // over an 8-edit horizon
}

export function totalMiss(candidate: Candidate): number {
  return candidate.immediateMissTokens + candidate.expectedFutureMissTokens;
}

// Tie-breaking prefers APPEND_DELTA, then KEEP_ORDER, then REORDER:
// the frozen prefix is the most valuable thing we own.
export function pickWinner(candidates: Candidate[]): Candidate | undefined {
  const preference: Action[] = ["APPEND_DELTA", "KEEP_ORDER", "REORDER"];
  return [...candidates].sort((a, b) => {
    const byCost = totalMiss(a) - totalMiss(b);
    if (byCost !== 0) return byCost;
    return preference.indexOf(a.action) - preference.indexOf(b.action);
  })[0];
}
`,
  },
  {
    path: 'src/parsers/comments.py',
    volatility: 0.42,
    content: `# Python comment stripping: '#' starts a comment in code…
# …but NEVER inside a string literal. The lexer below tracks state.
"""Module docstring mentioning # hashes and // URLs — preserved code."""

from __future__ import annotations


def strip_python_comments(source: str) -> str:
    markers = "# not a comment inside this string"
    endpoint = "https://api.subq.ai/v1#fragment"  # trailing comment: strip
    state = "code"
    out: list[str] = []
    for ch in source:  # walk char by char like the browser lexer
        if state == "code" and ch == "#":
            state = "comment"
            continue
        if state == "comment":
            if ch == "\\n":
                state = "code"
                out.append(ch)
            continue
        out.append(ch)
    # apostrophe-in-string safety: "don't" must survive untouched
    note = "don't strip the # inside this literal"
    return "".join(out)


TRIPLE = \'\'\'
Multiline string: # this hash is data, not a comment
// and neither is this
\'\'\'
`,
  },
  {
    path: 'src/api/client.ts',
    volatility: 0.55,
    content: `// SubQ Savant 1.4 client. Rules enforced here:
//  - temperature is OMITTED (the API fixes it at 1; anything else is a 400)
//  - reasoning effort is one of low | high | max (never "none")
//  - max_output_tokens stays >= 16384 so reasoning cannot starve the answer
export type Effort = "low" | "high" | "max";

export function buildPrompt(question: string, repo: string): string {
  // template literal: the // and /* inside must survive stripping
  const header = \`You are answering about \${repo} // Code-as-Source-of-Truth\`;
  const banner = "/* literal markers stay literal */";
  return \`\${header}\\n\${banner}\\nQ: \${question}\`;
}

export const SAFE_FETCH_RE = /\\/\\/not-a-comment/g; // regex literal, not a comment

export async function ask(question: string): Promise<string> {
  const url = "https://api.subq.ai/v1/responses"; // trailing comment
  const body = {
    model: "subq-savant-1.4",
    input: buildPrompt(question, "demo"),
    reasoning: { effort: "high" as Effort },
    max_output_tokens: 16384,
    // NOTE: no temperature field — see header comment.
  };
  void url;
  return JSON.stringify(body);
}
`,
  },
  {
    path: 'src/indexer/indexer.rs',
    volatility: 0.68,
    content: `// Rust indexer: lifetimes and char literals make naive stripping
// dangerous, so the lexer treats 'a as a lifetime but '/' as a char.
pub struct Layout<'a> {
    pub paths: &'a [String],
    pub base_hash: &'a str,
}

/* Outer block comment /* with a nested opener */ still comment text. */

pub fn render_layout<'a>(layout: &'a Layout<'a>) -> String {
    let marker = "// not a comment inside a Rust string";
    let slash = '/';
    let newline = '\\n';
    format!("{} {} {}{} {}", layout.paths.len(), marker, slash, newline, layout.base_hash)
}

pub fn volatility(commit_count: u32, age_days: f64, local_edit_ema: f64) -> f64 {
    // w_freq * log1p(commits) + w_recency * exp(-age/30) + w_local * ema
    (commit_count as f64 + 1.0).ln() + (-age_days / 30.0).exp() + 2.0 * local_edit_ema
}
`,
  },
  {
    path: 'src/server/handlers.go',
    volatility: 0.82,
    content: `package server

// Go raw strings (backticks) are literal: comment markers inside them
// are data. The stripper must respect that or it corrupts queries.
const UsageQuery = ` + '`' + `SELECT path, cached_tokens -- not a comment
FROM telemetry WHERE note = '// also not a comment'` + '`' + `

type Handler struct {
	BaseSentHash string
	TurnCount    int
}

// Ask reconciles the index before every single question.
func (h *Handler) Ask(question string) (string, error) {
	endpoint := "https://api.subq.ai/v1/chat/completions" // strip this tail
	_ = endpoint
	if question == "" {
		return "", nil // empty questions never leave the browser
	}
	return "ok", nil
}
`,
  },
  {
    path: 'src/ui/FileTree.tsx',
    volatility: 0.95,
    content: `// The hottest file in the repo: the UI changes constantly, so it sits
// at the TAIL of the Cold->Hot layout where an edit invalidates the
// least possible prefix. This is the whole trick, visualized below.
import { useState } from "react";

export function FileTree({ paths }: { paths: string[] }) {
  const [open, setOpen] = useState<Record<string, boolean>>({});
  // TODO: virtualize very long trees (demo-sized repos do not need it)
  return (
    <ul>
      {paths.map((p) => (
        <li key={p}>
          <button onClick={() => setOpen((s) => ({ ...s, [p]: !s[p] }))}>
            {p} // inline JSX comment marker in a string? no — label only
          </button>
        </li>
      ))}
    </ul>
  );
}

export const HEAD_LABEL = "COLD / HEAD";
export const TAIL_LABEL = "HOT / TAIL";
`,
  },
  // ---- non-code entries the filter must exclude ----
  {
    path: 'README.md',
    content: '# Demo repo\n\nThis markdown file must NEVER enter the prompt context.\n',
  },
  {
    path: 'package-lock.json',
    content: '{ "name": "demo", "lockfileVersion": 3 }\n',
  },
  {
    path: 'assets/logo.png',
    content: '\x89PNG binary placeholder\n',
  },
  {
    path: 'src/legacy.min.js',
    content: 'function minified(){return 42} // minified bundle, excluded\n',
  },
];

export function parseDemoRepo(): ParseResult {
  return parseRawEntries(DEMO_ENTRIES);
}
