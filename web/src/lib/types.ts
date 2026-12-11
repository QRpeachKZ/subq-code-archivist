// Shared, well-typed schema for the Archivist web console.
// Mirrors SPEC.md §3.2 / §3.3 (index record, cache constants) and the
// shape of public/benchmarks.json (synced copy of benchmarks/results.json).

export const CACHE_BLOCK_SIZE = 64;
export const UNCACHED_INPUT_PRICE_PER_M = 0.1;
export const CACHED_INPUT_PRICE_PER_M = 0.01;
export const OUTPUT_PRICE_PER_M = 0.5;
export const MAX_CONTEXT_TOKENS = 4_000_000;
export const DEFAULT_SOFT_BUDGET = 3_850_000;
export const DEFAULT_HORIZON = 8;
export const API_KEY_STORAGE_KEY = 'subq_archivist_api_key';

export type ReasoningEffort = 'low' | 'high' | 'max';
export type ApiEndpoint = 'responses' | 'chat';
export type Lang = 'en' | 'ru';

export interface CodeFile {
  path: string;
  language: string;
  rawContent: string;
  strippedContent: string;
  rawTokens: number;
  strippedTokens: number;
  /** 0 (cold/stable) .. 1+ (hot/volatile). Layout is ascending by this. */
  volatility: number;
  /** Short deterministic content hash of the stripped code. */
  hash: string;
  symbols: string[];
}

export interface RawEntry {
  path: string;
  content: string;
  volatility?: number;
}

export interface Telemetry {
  prompt_tokens: number;
  cached_tokens: number;
  cache_hit_pct: number;
  completion_tokens: number;
  latency_ms: number;
  cost_usd: number;
  saved_usd: number;
  strategy: string;
}

/** ---- benchmarks.json schema (public/benchmarks.json) ---- */

export interface BenchmarkHypothesis {
  question: string;
  winner: string;
  runner_up: string;
  full_context_accuracy: number;
  bm25_accuracy: number;
  accuracy_delta_points: number;
  verdict: string;
}

export interface BenchmarkRepoRow {
  repo: string;
  language: string;
  questions: number;
  full_context_accuracy: number;
  bm25_accuracy: number;
  full_context_latency_ms: number;
  bm25_latency_ms: number;
}

export interface CommentStrippingRow {
  repo: string;
  raw_tokens: number;
  stripped_tokens: number;
  saved_tokens: number;
  saved_pct: number;
}

export interface SubqTelemetryRow {
  label: string;
  turns: number;
  prompt_tokens: number;
  cached_tokens: number;
  cache_hit_pct: number;
  latency_ms_avg: number;
  cost_usd: number;
  saved_usd: number;
}

export interface SimulationPolicyRow {
  policy: string;
  cumulative_hit_pct: number;
  total_cost_usd: number;
  saved_usd: number;
  total_miss_tokens: number;
}

export interface BenchmarkReport {
  /** true until the real benchmark runner overwrites this file. */
  is_sample: boolean;
  generated_at: string;
  model: string;
  cache_block_tokens: number;
  hypothesis: BenchmarkHypothesis;
  benchmarks: BenchmarkRepoRow[];
  comment_stripping: CommentStrippingRow[];
  subq_telemetry: SubqTelemetryRow[];
  simulation: {
    note: string;
    policies: SimulationPolicyRow[];
  };
}
