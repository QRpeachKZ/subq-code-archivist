import { describe, expect, it } from 'vitest';
import {
  decideOptimizer,
  floorToBlock,
  inputCostUsd,
  preservedPrefixTokens,
  savedUsd,
  volatilityScore,
  type CurrentFile,
  type LayoutEntry,
} from './cacheMath';

const entry = (path: string, tokens: number, volatility: number, hash = path): LayoutEntry => ({
  path,
  hash,
  tokens,
  volatility,
});

describe('64-token block math', () => {
  it('floors to whole 64-token blocks', () => {
    expect(floorToBlock(0)).toBe(0);
    expect(floorToBlock(63)).toBe(0);
    expect(floorToBlock(64)).toBe(64);
    expect(floorToBlock(65)).toBe(64);
    expect(floorToBlock(10000)).toBe(9984);
  });

  it('preserves only the matching prefix, block-aligned', () => {
    const oldLayout = [entry('a.ts', 100, 0.1), entry('b.ts', 100, 0.5), entry('c.ts', 100, 0.9)];
    const changedMiddle = [entry('a.ts', 100, 0.1), entry('b.ts', 120, 0.6, 'b.ts@v2'), entry('c.ts', 100, 0.9)];
    expect(preservedPrefixTokens(oldLayout, changedMiddle)).toBe(64); // floor(100/64)*64
    expect(preservedPrefixTokens(oldLayout, oldLayout)).toBe(256); // floor(300/64)*64
    expect(preservedPrefixTokens(oldLayout, [entry('b.ts', 100, 0.5), ...oldLayout.slice(1)])).toBe(0);
  });

  it('prices cached vs uncached input at the SPEC rates', () => {
    expect(inputCostUsd(1_000_000, 0)).toBeCloseTo(0.1, 6);
    expect(inputCostUsd(1_000_000, 1_000_000)).toBeCloseTo(0.01, 6);
    expect(savedUsd(1_000_000)).toBeCloseTo(0.09, 6);
  });

  it('volatility increases with commits, recency and local edits', () => {
    expect(volatilityScore(100, 400, 0)).toBeLessThan(volatilityScore(100, 1, 0));
    expect(volatilityScore(1, 10, 0.9)).toBeGreaterThan(volatilityScore(1, 10, 0));
    expect(volatilityScore(50, 10, 0)).toBeGreaterThan(volatilityScore(1, 10, 0));
  });
});

function tenFiles(volatilityOf: (i: number) => number): { base: LayoutEntry[]; current: CurrentFile[] } {
  const base = Array.from({ length: 10 }, (_, i) => entry(`f${i}.ts`, 1000, volatilityOf(i), `f${i}@v1`));
  const current = base.map((e) => ({ path: e.path, hash: e.hash, tokens: e.tokens, volatility: e.volatility }));
  return { base, current };
}

describe('decideOptimizer', () => {
  it('NO_CHANGE when nothing changed reuses the exact prefix', () => {
    const { base, current } = tenFiles((i) => i / 10);
    const decision = decideOptimizer(base, current, []);
    expect(decision.action).toBe('NO_CHANGE');
    expect(decision.candidates).toHaveLength(0);
  });

  it('APPEND_DELTA wins for a TAIL edit: base prefix preserved 64-aligned', () => {
    const { base, current } = tenFiles((i) => 0.1 + i * 0.09);
    const edited = current.map((f) => (f.path === 'f9.ts' ? { ...f, hash: 'f9@v2', tokens: 1050 } : f));
    const decision = decideOptimizer(base, edited, ['f9.ts']);
    expect(decision.action).toBe('APPEND_DELTA');
    const append = decision.candidates.find((c) => c.action === 'APPEND_DELTA');
    const keep = decision.candidates.find((c) => c.action === 'KEEP_ORDER');
    expect(append).toBeDefined();
    expect(keep).toBeDefined();
    // Frozen base: 10000 tokens preserved down to 64-blocks.
    expect(append?.preservedTokens).toBe(9984);
    expect((append?.preservedTokens ?? 0)).toBeGreaterThanOrEqual(keep?.preservedTokens ?? Infinity);
    // Winner is the true minimum under the SPEC cost model (+ tie preference).
    const minTotal = Math.min(...decision.candidates.map((c) => c.totalMissTokens));
    expect(decision.winner?.totalMissTokens).toBeCloseTo(minTotal, 6);
  });

  it('REORDER is rejected when it causes more cache-miss than keeping order (HEAD edit)', () => {
    const { base, current } = tenFiles((i) => 0.1 + i * 0.09);
    const edited = current.map((f) =>
      f.path === 'f0.ts' ? { ...f, hash: 'f0@v2', tokens: 1100, volatility: 0.95 } : f,
    );
    const decision = decideOptimizer(base, edited, ['f0.ts']);
    expect(decision.action).not.toBe('REORDER');
    expect(decision.reorderCandidate).not.toBeNull();
    expect(decision.reorderRejected).toBe(true);
    expect(decision.reorderCandidate?.totalMissTokens).toBeGreaterThan(decision.winner?.totalMissTokens ?? Infinity);
    // KEEP_ORDER after a HEAD edit preserves nothing.
    const keep = decision.candidates.find((c) => c.action === 'KEEP_ORDER');
    expect(keep?.preservedTokens).toBe(0);
  });

  it('REORDER wins when the existing order is catastrophically wrong', () => {
    const base = [entry('a.ts', 6400, 0.9, 'a@v1'), entry('b.ts', 6400, 0.1, 'b@v1'), entry('c.ts', 6400, 0.5, 'c@v1')];
    const current: CurrentFile[] = [
      { path: 'a.ts', hash: 'a@v1', tokens: 6400, volatility: 0.9 },
      { path: 'b.ts', hash: 'b@v2', tokens: 6400, volatility: 0.1 },
      { path: 'c.ts', hash: 'c@v1', tokens: 6400, volatility: 0.5 },
    ];
    const decision = decideOptimizer(base, current, ['b.ts']);
    expect(decision.action).toBe('REORDER');
    expect(decision.reorderRejected).toBe(false);
  });

  it('delta queue boundary: length == maxDeltaCount (12) is still eligible, 13 is not', () => {
    const { base, current } = tenFiles((i) => 0.1 + i * 0.09);
    const edited = current.map((f) => (f.path === 'f9.ts' ? { ...f, hash: 'f9@v2', tokens: 1050 } : f));
    const atCap = decideOptimizer(base, edited, ['f9.ts'], { deltaQueueLength: 12 });
    expect(atCap.candidates.some((c) => c.action === 'APPEND_DELTA')).toBe(true);
    const overCap = decideOptimizer(base, edited, ['f9.ts'], { deltaQueueLength: 13 });
    expect(overCap.candidates.some((c) => c.action === 'APPEND_DELTA')).toBe(false);
  });

  it('APPEND_DELTA is ineligible beyond the delta ratio / queue caps', () => {
    const base = [entry('a.ts', 1000, 0.1, 'a@v1'), entry('b.ts', 1000, 0.9, 'b@v1')];
    const current: CurrentFile[] = [
      { path: 'a.ts', hash: 'a@v1', tokens: 1000, volatility: 0.1 },
      { path: 'b.ts', hash: 'b@v2', tokens: 1000, volatility: 0.9 },
    ];
    const decision = decideOptimizer(base, current, ['b.ts']);
    // delta 1000 / base 2000 = 50% > 15% cap
    expect(decision.candidates.some((c) => c.action === 'APPEND_DELTA')).toBe(false);
    expect(['KEEP_ORDER', 'REORDER']).toContain(decision.action);
  });
});
