import {
  decideOptimizer,
  inputCostUsd,
  layoutTokens,
  preservedPrefixTokens,
  savedUsd,
  type DecisionResult,
  type LayoutEntry,
} from './cacheMath';
import { DEFAULT_HORIZON } from './types';
import type { CodeFile } from './types';

export type PolicyId =
  | 'alphabetical'
  | 'naive_recency_reorder'
  | 'static_churn'
  | 'dynamic_cache_aware';

export const POLICY_IDS: PolicyId[] = [
  'alphabetical',
  'naive_recency_reorder',
  'static_churn',
  'dynamic_cache_aware',
];

export const POLICY_LABELS: Record<PolicyId, string> = {
  alphabetical: 'Alphabetical',
  naive_recency_reorder: 'Naive Recency Reorder',
  static_churn: 'Static Churn Order',
  dynamic_cache_aware: 'Dynamic Cache-Aware',
};

export const POLICY_COLORS: Record<PolicyId, string> = {
  alphabetical: '#38bdf8',
  naive_recency_reorder: '#f43f5e',
  static_churn: '#f59e0b',
  dynamic_cache_aware: '#10b981',
};

export interface SimFile {
  path: string;
  tokens: number;
  volatility: number;
  hash: string;
  version: number;
}

export interface SimEvent {
  label: string;
  editedPaths: string[];
}

export interface PolicyStep {
  policy: PolicyId;
  layout: LayoutEntry[];
  totalTokens: number;
  preservedTokens: number;
  missTokens: number;
  deltaTokens: number;
  hitPct: number;
  costUsd: number;
  savedUsd: number;
  cumulativeHitPct: number;
  cumulativeCostUsd: number;
  cumulativeSavedUsd: number;
  cumulativeMissTokens: number;
}

export interface SimStep {
  index: number;
  label: string;
  editedPaths: string[];
  policies: Record<PolicyId, PolicyStep>;
  /** Dynamic optimizer decision for this step (null on the cold step 0). */
  decision: DecisionResult | null;
}

export interface SimulationResult {
  steps: SimStep[];
  finalFiles: SimFile[];
  initialOrder: string[];
}

export function simFilesFromCodeFiles(files: CodeFile[]): SimFile[] {
  return files.map((f) => ({
    path: f.path,
    tokens: f.strippedTokens,
    volatility: f.volatility,
    hash: f.hash,
    version: 1,
  }));
}

function coldToHot(files: SimFile[]): SimFile[] {
  return [...files].sort((a, b) => a.volatility - b.volatility || a.path.localeCompare(b.path));
}

export function initialLayout(files: SimFile[], policy: PolicyId, staticOrder: string[]): LayoutEntry[] {
  const toEntry = (f: SimFile): LayoutEntry => ({
    path: f.path,
    hash: f.hash,
    tokens: f.tokens,
    volatility: f.volatility,
  });
  switch (policy) {
    case 'alphabetical':
      return [...files].sort((a, b) => a.path.localeCompare(b.path)).map(toEntry);
    case 'naive_recency_reorder':
      // Hottest first: churny files sit at HEAD where an edit is fatal.
      return [...files]
        .sort((a, b) => b.volatility - a.volatility || a.path.localeCompare(b.path))
        .map(toEntry);
    case 'static_churn':
      return staticOrder
        .map((p) => files.find((f) => f.path === p))
        .filter((f): f is SimFile => Boolean(f))
        .map(toEntry);
    case 'dynamic_cache_aware':
      return coldToHot(files).map(toEntry);
  }
}

/** Deterministic pseudo edit size: −3% … +9% of the file, by path+version. */
export function editedTokens(path: string, version: number, oldTokens: number): number {
  let h = 0;
  for (const ch of path) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  const pct = (((h + version * 7919) % 13) - 3) / 100;
  return Math.max(16, Math.round(oldTokens * (1 + pct)));
}

function layoutForPolicy(
  policy: PolicyId,
  files: SimFile[],
  staticOrder: string[],
  dynamicLayout: LayoutEntry[] | null,
  decision: DecisionResult | null,
): LayoutEntry[] {
  if (policy === 'dynamic_cache_aware') {
    if (decision?.winner) return decision.winner.layout;
    return dynamicLayout ?? initialLayout(files, policy, staticOrder);
  }
  return initialLayout(files, policy, staticOrder);
}

export function runSimulation(
  initialFiles: SimFile[],
  events: SimEvent[],
  horizon: number = DEFAULT_HORIZON,
): SimulationResult {
  const initialOrder = coldToHot(initialFiles).map((f) => f.path);
  let files: SimFile[] = initialFiles.map((f) => ({ ...f }));

  const prevLayouts = new Map<PolicyId, LayoutEntry[]>();
  const cumulative = new Map<PolicyId, { prompt: number; cached: number; cost: number; saved: number; miss: number }>();
  for (const p of POLICY_IDS) {
    prevLayouts.set(p, initialLayout(files, p, initialOrder));
    cumulative.set(p, { prompt: 0, cached: 0, cost: 0, saved: 0, miss: 0 });
  }
  let dynamicLayout: LayoutEntry[] = prevLayouts.get('dynamic_cache_aware') ?? [];
  let deltaQueueLength = 0;

  const steps: SimStep[] = [];

  const recordStep = (
    label: string,
    editedPaths: string[],
    decision: DecisionResult | null,
    isColdStep: boolean,
  ): void => {
    const policies = {} as Record<PolicyId, PolicyStep>;
    for (const policy of POLICY_IDS) {
      const layout = layoutForPolicy(policy, files, initialOrder, dynamicLayout, decision);
      const prev = prevLayouts.get(policy) ?? [];
      const preservedTokens = isColdStep ? 0 : preservedPrefixTokens(prev, layout);
      const totalTokens = layoutTokens(layout);
      const missTokens = Math.max(0, totalTokens - preservedTokens);
      const deltaTokens =
        policy === 'dynamic_cache_aware' && decision?.action === 'APPEND_DELTA'
          ? decision.deltaTokens
          : 0;
      const cum = cumulative.get(policy) as { prompt: number; cached: number; cost: number; saved: number; miss: number };
      cum.prompt += totalTokens;
      cum.cached += preservedTokens;
      cum.miss += missTokens;
      cum.cost += inputCostUsd(totalTokens, preservedTokens);
      cum.saved += savedUsd(preservedTokens);
      policies[policy] = {
        policy,
        layout,
        totalTokens,
        preservedTokens,
        missTokens,
        deltaTokens,
        hitPct: totalTokens > 0 ? (preservedTokens / totalTokens) * 100 : 0,
        costUsd: inputCostUsd(totalTokens, preservedTokens),
        savedUsd: savedUsd(preservedTokens),
        cumulativeHitPct: cum.prompt > 0 ? (cum.cached / cum.prompt) * 100 : 0,
        cumulativeCostUsd: cum.cost,
        cumulativeSavedUsd: cum.saved,
        cumulativeMissTokens: cum.miss,
      };
      prevLayouts.set(policy, layout);
      if (policy === 'dynamic_cache_aware') dynamicLayout = layout;
    }
    steps.push({ index: steps.length, label, editedPaths, policies, decision });
  };

  // Step 0: cold send, nothing cached yet.
  recordStep('Initial send — cold cache', [], null, true);

  for (const event of events) {
    const edited = event.editedPaths.filter((p) => files.some((f) => f.path === p));
    if (edited.length === 0) continue;
    const editedSet = new Set(edited);
    files = files.map((f) => {
      if (!editedSet.has(f.path)) return f;
      const version = f.version + 1;
      return {
        ...f,
        version,
        tokens: editedTokens(f.path, version, f.tokens),
        volatility: Math.min(1.5, f.volatility + 0.18),
        hash: `${f.path}@v${version}`,
      };
    });

    const decision = decideOptimizer(
      dynamicLayout,
      files.map((f) => ({ path: f.path, hash: f.hash, tokens: f.tokens, volatility: f.volatility })),
      editedSet,
      { horizon, deltaQueueLength },
    );
    if (decision.action === 'APPEND_DELTA') deltaQueueLength += 1;
    else if (decision.action === 'REORDER' || decision.action === 'KEEP_ORDER') deltaQueueLength = 0;

    recordStep(event.label, edited, decision, false);
  }

  return { steps, finalFiles: files, initialOrder };
}

/** Ordered Cold→Hot paths for a file set (head = coldest). */
export function coldHotPaths(files: SimFile[]): string[] {
  return coldToHot(files).map((f) => f.path);
}
