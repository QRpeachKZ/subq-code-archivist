import { describe, expect, it } from 'vitest';
import {
  POLICY_IDS,
  coldHotPaths,
  runSimulation,
  type SimFile,
} from './simulator';

// 8 files × 1000 tok: a single edit is 12.5% of the base, inside the
// 15% APPEND_DELTA eligibility cap. Paths are anti-correlated with
// volatility so Alphabetical ≠ Cold→Hot.
const files: SimFile[] = [
  { path: 'h_cold.ts', tokens: 1000, volatility: 0.05, hash: 'h@v1', version: 1 },
  { path: 'g.ts', tokens: 1000, volatility: 0.2, hash: 'g@v1', version: 1 },
  { path: 'f.ts', tokens: 1000, volatility: 0.35, hash: 'f@v1', version: 1 },
  { path: 'e.ts', tokens: 1000, volatility: 0.5, hash: 'e@v1', version: 1 },
  { path: 'd.ts', tokens: 1000, volatility: 0.65, hash: 'd@v1', version: 1 },
  { path: 'c.ts', tokens: 1000, volatility: 0.8, hash: 'c@v1', version: 1 },
  { path: 'b.ts', tokens: 1000, volatility: 0.9, hash: 'b@v1', version: 1 },
  { path: 'a_tail.ts', tokens: 1000, volatility: 0.98, hash: 'a@v1', version: 1 },
];

describe('runSimulation', () => {
  it('cold step 0: every policy misses everything', () => {
    const result = runSimulation(files, []);
    expect(result.steps).toHaveLength(1);
    for (const p of POLICY_IDS) {
      expect(result.steps[0]?.policies[p].preservedTokens).toBe(0);
      expect(result.steps[0]?.policies[p].cumulativeHitPct).toBe(0);
    }
    expect(coldHotPaths(files)).toEqual([
      'h_cold.ts', 'g.ts', 'f.ts', 'e.ts', 'd.ts', 'c.ts', 'b.ts', 'a_tail.ts',
    ]);
  });

  it('editing the HOT tail: dynamic beats naive/static/alphabetical on cumulative hit', () => {
    const result = runSimulation(files, [{ label: 'edit tail', editedPaths: ['a_tail.ts'] }]);
    const last = result.steps[result.steps.length - 1];
    expect(last).toBeDefined();
    if (!last) return;
    const dyn = last.policies.dynamic_cache_aware;
    expect(dyn.cumulativeHitPct).toBeGreaterThan(last.policies.naive_recency_reorder.cumulativeHitPct);
    expect(dyn.cumulativeHitPct).toBeGreaterThan(last.policies.static_churn.cumulativeHitPct);
    expect(dyn.preservedTokens).toBeGreaterThan(0);
    expect(last.decision).not.toBeNull();
  });

  it('editing the COLD head is catastrophic for static order but not for dynamic append', () => {
    const result = runSimulation(files, [{ label: 'edit head', editedPaths: ['h_cold.ts'] }]);
    const last = result.steps[result.steps.length - 1];
    if (!last) throw new Error('no step');
    expect(last.policies.static_churn.preservedTokens).toBe(0);
    expect(last.policies.dynamic_cache_aware.preservedTokens).toBeGreaterThan(0);
    expect(last.policies.dynamic_cache_aware.cumulativeHitPct).toBeGreaterThan(
      last.policies.static_churn.cumulativeHitPct,
    );
  });

  it('cumulative cost falls as the dynamic cache-hit rate climbs', () => {
    const result = runSimulation(files, [
      { label: 'e1', editedPaths: ['a_tail.ts'] },
      { label: 'e2', editedPaths: ['c.ts'] },
      { label: 'e3', editedPaths: ['a_tail.ts'] },
    ]);
    const last = result.steps[result.steps.length - 1];
    if (!last) throw new Error('no step');
    expect(last.policies.dynamic_cache_aware.cumulativeSavedUsd).toBeGreaterThan(0);
    expect(last.policies.dynamic_cache_aware.cumulativeCostUsd).toBeLessThan(
      last.policies.naive_recency_reorder.cumulativeCostUsd,
    );
    expect(last.decision?.action).not.toBe('NO_CHANGE');
  });
});
