import {
  CACHE_BLOCK_SIZE,
  CACHED_INPUT_PRICE_PER_M,
  DEFAULT_HORIZON,
  OUTPUT_PRICE_PER_M,
  UNCACHED_INPUT_PRICE_PER_M,
} from './types';

// ---- 64-token prefix math (SPEC §3.3) ----

export function floorToBlock(tokens: number): number {
  return Math.floor(tokens / CACHE_BLOCK_SIZE) * CACHE_BLOCK_SIZE;
}

export interface LayoutEntry {
  path: string;
  hash: string;
  tokens: number;
  volatility: number;
}

export interface CurrentFile {
  path: string;
  hash: string;
  tokens: number;
  volatility: number;
}

/**
 * Preserved prefix: scan from token 0 while path+hash match, then round the
 * matching token sum DOWN to a whole number of 64-token KV blocks.
 */
export function preservedPrefixTokens(oldLayout: LayoutEntry[], newLayout: LayoutEntry[]): number {
  let matched = 0;
  const n = Math.min(oldLayout.length, newLayout.length);
  for (let i = 0; i < n; i += 1) {
    const a = oldLayout[i];
    const b = newLayout[i];
    if (!a || !b || a.path !== b.path || a.hash !== b.hash) break;
    matched += b.tokens;
  }
  return floorToBlock(matched);
}

export function layoutTokens(layout: LayoutEntry[]): number {
  return layout.reduce((s, e) => s + e.tokens, 0);
}

/** volatility(f) = w_freq·log1p(commits) + w_recency·e^(−age/30d) + w_local·ema */
export function volatilityScore(commitCount: number, ageDays: number, localEditEma: number): number {
  return (
    Math.log1p(Math.max(0, commitCount)) +
    Math.exp(-Math.max(0, ageDays) / 30.0) +
    2 * Math.max(0, localEditEma)
  );
}

/**
 * E_miss_per_edit(L) = Σᵢ pᵢ · (total − floor(prefixBefore(i)/64)·64),
 * pᵢ ∝ volatilityᵢ + ε (SPEC §3.3).
 */
export function expectedMissPerEdit(layout: LayoutEntry[]): number {
  const total = layoutTokens(layout);
  if (total === 0 || layout.length === 0) return 0;
  const weights = layout.map((e) => Math.max(0, e.volatility) + 0.01);
  const weightSum = weights.reduce((s, w) => s + w, 0) || 1;
  let expected = 0;
  let prefixBefore = 0;
  layout.forEach((entry, i) => {
    const p = (weights[i] ?? 0) / weightSum;
    const missIfEdited = total - floorToBlock(prefixBefore);
    expected += p * missIfEdited;
    prefixBefore += entry.tokens;
  });
  return expected;
}

// ---- cost helpers ----

export function inputCostUsd(promptTokens: number, cachedTokens: number): number {
  const uncached = Math.max(0, promptTokens - cachedTokens);
  return (
    (uncached / 1_000_000) * UNCACHED_INPUT_PRICE_PER_M +
    (cachedTokens / 1_000_000) * CACHED_INPUT_PRICE_PER_M
  );
}

export function totalCostUsd(
  promptTokens: number,
  cachedTokens: number,
  completionTokens: number,
): number {
  return (
    inputCostUsd(promptTokens, cachedTokens) +
    (completionTokens / 1_000_000) * OUTPUT_PRICE_PER_M
  );
}

/** Dollars saved vs paying the uncached rate on every input token. */
export function savedUsd(cachedTokens: number): number {
  return (
    (cachedTokens / 1_000_000) * (UNCACHED_INPUT_PRICE_PER_M - CACHED_INPUT_PRICE_PER_M)
  );
}

export function cacheHitPct(promptTokens: number, cachedTokens: number): number {
  if (promptTokens <= 0) return 0;
  return Math.min(100, (cachedTokens / promptTokens) * 100);
}

// ---- dynamic optimizer: KEEP_ORDER vs APPEND_DELTA vs REORDER ----

export type OptimizerAction = 'NO_CHANGE' | 'KEEP_ORDER' | 'APPEND_DELTA' | 'REORDER';

export interface CandidateEval {
  action: Exclude<OptimizerAction, 'NO_CHANGE'>;
  layout: LayoutEntry[];
  preservedTokens: number;
  immediateMissTokens: number;
  expectedMissPerEdit: number;
  totalMissTokens: number;
  hitPct: number;
}

export interface DecisionResult {
  action: OptimizerAction;
  /** Present unless NO_CHANGE. */
  winner: CandidateEval | null;
  candidates: CandidateEval[];
  changedPaths: string[];
  addedPaths: string[];
  deletedPaths: string[];
  deltaTokens: number;
  /** True when REORDER lost because its total miss cost was higher. */
  reorderRejected: boolean;
  reorderCandidate: CandidateEval | null;
  horizon: number;
}

export interface OptimizerOptions {
  horizon?: number;
  maxDeltaRatio?: number;
  maxDeltaCount?: number;
  /** Deltas already queued in the frozen base prefix. */
  deltaQueueLength?: number;
}

function buildKeepLayout(
  baseLayout: LayoutEntry[],
  currentByPath: Map<string, CurrentFile>,
  added: CurrentFile[],
): LayoutEntry[] {
  const seen = new Set<string>();
  const layout: LayoutEntry[] = [];
  for (const entry of baseLayout) {
    if (seen.has(entry.path)) continue; // compact superseded delta duplicates
    seen.add(entry.path);
    const cur = currentByPath.get(entry.path);
    if (!cur) continue; // deleted
    layout.push({ path: cur.path, hash: cur.hash, tokens: cur.tokens, volatility: cur.volatility });
  }
  for (const f of added) {
    layout.push({ path: f.path, hash: f.hash, tokens: f.tokens, volatility: f.volatility });
  }
  return layout;
}

/**
 * Expected future miss per edit under the APPEND_DELTA policy.
 * The base prefix stays frozen, so a future edit appends another delta:
 * the miss is exactly that file's delta tokens (SPEC: "Immediate miss =
 * delta_tokens only"), extended over the horizon. Bounded in practice by
 * the delta-queue cap (default 12), at which point compaction is forced.
 * Probabilities are over unique files (latest entry per path).
 */
export function expectedMissPerEditAppend(layout: LayoutEntry[]): number {
  const latestByPath = new Map<string, LayoutEntry>();
  for (const e of layout) latestByPath.set(e.path, e);
  const files = [...latestByPath.values()];
  const weights = files.map((f) => Math.max(0, f.volatility) + 0.01);
  const weightSum = weights.reduce((s, w) => s + w, 0) || 1;
  return files.reduce((sum, f, i) => sum + ((weights[i] ?? 0) / weightSum) * f.tokens, 0);
}

function evaluateCandidate(
  action: CandidateEval['action'],
  baseLayout: LayoutEntry[],
  layout: LayoutEntry[],
  horizon: number,
): CandidateEval {
  const total = layoutTokens(layout);
  const preservedTokens = preservedPrefixTokens(baseLayout, layout);
  const immediateMissTokens = Math.max(0, total - preservedTokens);
  const expMiss =
    action === 'APPEND_DELTA' ? expectedMissPerEditAppend(layout) : expectedMissPerEdit(layout);
  return {
    action,
    layout,
    preservedTokens,
    immediateMissTokens,
    expectedMissPerEdit: expMiss,
    totalMissTokens: immediateMissTokens + horizon * expMiss,
    hitPct: cacheHitPct(total, preservedTokens),
  };
}

// Tie-break preference: APPEND_DELTA > KEEP_ORDER > REORDER (SPEC §3.3).
const TIE_PREFERENCE: Record<CandidateEval['action'], number> = {
  APPEND_DELTA: 0,
  KEEP_ORDER: 1,
  REORDER: 2,
};

export function decideOptimizer(
  baseLayout: LayoutEntry[],
  currentFiles: CurrentFile[],
  changedPathsInput: Iterable<string>,
  options: OptimizerOptions = {},
): DecisionResult {
  const horizon = options.horizon ?? DEFAULT_HORIZON;
  const maxDeltaRatio = options.maxDeltaRatio ?? 0.15;
  const maxDeltaCount = options.maxDeltaCount ?? 12;
  const deltaQueueLength = options.deltaQueueLength ?? 0;

  const basePaths = new Set(baseLayout.map((e) => e.path));
  const currentByPath = new Map(currentFiles.map((f) => [f.path, f]));
  const changedSet = new Set(changedPathsInput);

  const added = currentFiles.filter((f) => !basePaths.has(f.path));
  const addedPaths = added.map((f) => f.path);
  const deletedPaths = [...basePaths].filter((p) => !currentByPath.has(p));
  const changedPaths = [...changedSet].filter((p) => currentByPath.has(p));
  const changedFiles = currentFiles.filter((f) => changedSet.has(f.path));
  const hasChanges = changedPaths.length > 0 || added.length > 0 || deletedPaths.length > 0;

  const baseTokens = layoutTokens(baseLayout);
  const deltaTokens =
    changedPaths.reduce((s, p) => s + (currentByPath.get(p)?.tokens ?? 0), 0) +
    added.reduce((s, f) => s + f.tokens, 0) +
    deletedPaths.length * 12;

  if (!hasChanges) {
    return {
      action: 'NO_CHANGE',
      winner: null,
      candidates: [],
      changedPaths,
      addedPaths,
      deletedPaths,
      deltaTokens: 0,
      reorderRejected: false,
      reorderCandidate: null,
      horizon,
    };
  }

  const candidates: CandidateEval[] = [];

  // KEEP_ORDER: update in place, drop deleted, append added at TAIL.
  candidates.push(
    evaluateCandidate('KEEP_ORDER', baseLayout, buildKeepLayout(baseLayout, currentByPath, added), horizon),
  );

  // APPEND_DELTA: freeze base 100%, append [DELTA UPDATE] block at TAIL.
  const deltaEligible =
    baseTokens > 0 &&
    deltaTokens / baseTokens <= maxDeltaRatio &&
    deltaQueueLength <= maxDeltaCount;
  if (deltaEligible) {
    const deltaEntries: LayoutEntry[] = [
      ...changedFiles.map((f) => ({
        path: f.path,
        hash: f.hash,
        tokens: f.tokens,
        volatility: f.volatility,
      })),
      ...added.map((f) => ({ path: f.path, hash: f.hash, tokens: f.tokens, volatility: f.volatility })),
      ...deletedPaths.map((p) => ({ path: p, hash: `${p}#deleted`, tokens: 12, volatility: 0.1 })),
    ];
    candidates.push(
      evaluateCandidate('APPEND_DELTA', baseLayout, [...baseLayout, ...deltaEntries], horizon),
    );
  }

  // REORDER: full Cold→Hot re-sort by updated volatility, deltas compacted.
  const reorderLayout: LayoutEntry[] = [...currentFiles]
    .sort((a, b) => a.volatility - b.volatility || a.path.localeCompare(b.path))
    .map((f) => ({ path: f.path, hash: f.hash, tokens: f.tokens, volatility: f.volatility }));
  const reorderCandidate = evaluateCandidate('REORDER', baseLayout, reorderLayout, horizon);
  candidates.push(reorderCandidate);

  const sorted = [...candidates].sort((a, b) => {
    const costDiff = a.totalMissTokens - b.totalMissTokens;
    if (Math.abs(costDiff) > 1e-9) return costDiff;
    return TIE_PREFERENCE[a.action] - TIE_PREFERENCE[b.action];
  });
  const winner = sorted[0] ?? null;
  const reorderRejected = winner !== null && winner.action !== 'REORDER' && reorderCandidate.totalMissTokens > winner.totalMissTokens;

  return {
    action: winner?.action ?? 'KEEP_ORDER',
    winner,
    candidates,
    changedPaths,
    addedPaths,
    deletedPaths,
    deltaTokens,
    reorderRejected,
    reorderCandidate,
    horizon,
  };
}
