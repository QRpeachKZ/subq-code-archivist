import { describe, expect, it, vi } from 'vitest';
import {
  FALLBACK_BENCHMARKS,
  loadBenchmarks,
  validateBenchmarkReport,
} from './benchmarks';

const clone = (v: unknown): Record<string, unknown> =>
  JSON.parse(JSON.stringify(v)) as Record<string, unknown>;

const jsonFetch = (body: unknown, status = 200): typeof fetch =>
  vi.fn(async () =>
    new Response(JSON.stringify(body), {
      status,
      headers: { 'Content-Type': 'application/json' },
    }),
  ) as unknown as typeof fetch;

describe('validateBenchmarkReport', () => {
  it('accepts the embedded sample (full shape)', () => {
    const report = validateBenchmarkReport(clone(FALLBACK_BENCHMARKS));
    expect(report.model).toBe('subq-savant-1.4');
    expect(report.benchmarks.length).toBeGreaterThan(0);
    expect(report.simulation.policies.length).toBe(4);
  });

  it('rejects non-objects and missing scalar fields', () => {
    expect(() => validateBenchmarkReport(null)).toThrow(/root/);
    expect(() => validateBenchmarkReport([])).toThrow(/root/);
    const broken = clone(FALLBACK_BENCHMARKS);
    delete broken['model'];
    expect(() => validateBenchmarkReport(broken)).toThrow(/model/);
    const badSample = clone(FALLBACK_BENCHMARKS);
    badSample['is_sample'] = 'yes';
    expect(() => validateBenchmarkReport(badSample)).toThrow(/is_sample/);
  });

  it('rejects a missing/invalid hypothesis', () => {
    const missing = clone(FALLBACK_BENCHMARKS);
    delete missing['hypothesis'];
    expect(() => validateBenchmarkReport(missing)).toThrow(/hypothesis/);
    const badField = clone(FALLBACK_BENCHMARKS);
    (badField['hypothesis'] as Record<string, unknown>)['winner'] = 42;
    expect(() => validateBenchmarkReport(badField)).toThrow(/hypothesis\.winner/);
  });

  it('rejects malformed row arrays in every section', () => {
    for (const section of ['benchmarks', 'comment_stripping', 'subq_telemetry'] as const) {
      const broken = clone(FALLBACK_BENCHMARKS);
      broken[section] = 'not-an-array';
      expect(() => validateBenchmarkReport(broken), section).toThrow(/root/);
      const badRow = clone(FALLBACK_BENCHMARKS);
      const rows = badRow[section] as Record<string, unknown>[];
      delete rows[0]![Object.keys(rows[0] ?? {})[0] as keyof typeof rows[0]];
      expect(() => validateBenchmarkReport(badRow), section).toThrow();
    }
  });

  it('rejects a simulation without policies', () => {
    const missing = clone(FALLBACK_BENCHMARKS);
    delete (missing['simulation'] as Record<string, unknown>)['policies'];
    expect(() => validateBenchmarkReport(missing)).toThrow(/simulation\.policies/);
    const badRow = clone(FALLBACK_BENCHMARKS);
    const policies = (badRow['simulation'] as Record<string, unknown>)['policies'] as Record<string, unknown>[];
    policies[0]!['cumulative_hit_pct'] = 'high';
    expect(() => validateBenchmarkReport(badRow)).toThrow(/cumulative_hit_pct/);
  });
});

describe('loadBenchmarks fallback + loadWarning', () => {
  it('valid file: returns the report with no warning', async () => {
    const { report, loadWarning } = await loadBenchmarks(jsonFetch(FALLBACK_BENCHMARKS));
    expect(loadWarning).toBeNull();
    expect(report.hypothesis.winner).toContain('Full-Context AST');
  });

  it('HTTP error: falls back to the sample with a non-blocking warning naming the status', async () => {
    const { report, loadWarning } = await loadBenchmarks(jsonFetch({ error: 'boom' }, 500));
    expect(report.is_sample).toBe(true);
    expect(loadWarning).toContain('500');
    expect(loadWarning).toContain('benchmarks.json');
  });

  it('invalid shape: falls back with a warning naming the failed section', async () => {
    const broken = clone(FALLBACK_BENCHMARKS);
    delete broken['hypothesis'];
    const { report, loadWarning } = await loadBenchmarks(jsonFetch(broken));
    expect(report).toBe(FALLBACK_BENCHMARKS);
    expect(loadWarning).toContain('hypothesis');
  });

  it('network failure: falls back with a warning instead of throwing', async () => {
    const fetchImpl = vi.fn(async () => {
      throw new Error('network down');
    }) as unknown as typeof fetch;
    const { report, loadWarning } = await loadBenchmarks(fetchImpl);
    expect(report.is_sample).toBe(true);
    expect(loadWarning).toContain('network down');
  });
});
