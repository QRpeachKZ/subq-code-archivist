import { useMemo, useState } from 'react';
import { parseDemoRepo } from '../lib/demoRepo';
import { fmt, tr } from '../lib/i18n';
import {
  POLICY_COLORS,
  POLICY_IDS,
  POLICY_LABELS,
  coldHotPaths,
  runSimulation,
  simFilesFromCodeFiles,
  type SimEvent,
} from '../lib/simulator';
import { CACHE_BLOCK_SIZE, type Lang } from '../lib/types';
import { MultiLineChart } from './Charts';

const money = (v: number) => `$${v.toFixed(6)}`;
const num = (v: number) => Math.round(v).toLocaleString();
const basename = (p: string) => p.split('/').pop() ?? p;

export function Simulator({ lang }: { lang: Lang }) {
  const initialFiles = useMemo(() => simFilesFromCodeFiles(parseDemoRepo().files), []);
  const [events, setEvents] = useState<SimEvent[]>([]);
  const coldHot = useMemo(() => coldHotPaths(initialFiles), [initialFiles]);

  const result = useMemo(() => runSimulation(initialFiles, events), [initialFiles, events]);
  const steps = result.steps;
  const lastStep = steps[steps.length - 1];
  const lastDecision = lastStep?.decision ?? null;
  const lastDynamic = lastStep?.policies.dynamic_cache_aware;

  const appendEvents = (next: SimEvent[]) => setEvents((prev) => [...prev, ...next]);
  const editFile = (path: string) =>
    appendEvents([{ label: `Edit ${basename(path)}`, editedPaths: [path] }]);

  const presetHot = () => {
    const p = coldHot[coldHot.length - 1];
    if (p) editFile(p);
  };
  const presetCold = () => {
    const p = coldHot[0];
    if (p) editFile(p);
  };
  const presetShift = () => {
    const picks = [coldHot[coldHot.length - 1], coldHot[coldHot.length - 2], coldHot[Math.floor(coldHot.length / 2)]].filter(
      (p): p is string => Boolean(p),
    );
    appendEvents(picks.map((p, i) => ({ label: `Shift churn #${i + 1} — ${basename(p)}`, editedPaths: [p] })));
  };
  const presetReplay = () => {
    const n = coldHot.length;
    const mid = Math.floor(n / 2);
    const seq = [n - 1, mid, 0, n - 2, mid + 1, n - 1, 1, mid];
    appendEvents(
      seq
        .map((idx, i) => ({ idx, i }))
        .filter(({ idx }) => idx >= 0 && idx < n)
        .map(({ idx, i }) => ({
          label: `Replay commit ${i + 1} — ${basename(coldHot[idx] as string)}`,
          editedPaths: [coldHot[idx] as string],
        })),
    );
  };

  // ---- prefix visualization ----
  const vizLayout = lastDynamic?.layout ?? [];
  const prevDynamicLength = (() => {
    if (!lastStep || lastStep.index === 0) return vizLayout.length;
    const prev = steps[lastStep.index - 1];
    return prev ? prev.policies.dynamic_cache_aware.layout.length : vizLayout.length;
  })();
  const preservedTokens = lastDynamic?.preservedTokens ?? 0;
  let vizCursor = 0;
  const vizSegments = vizLayout.map((entry, idx) => {
    const start = vizCursor;
    const end = vizCursor + entry.tokens;
    vizCursor = end;
    const isDelta =
      lastDecision?.action === 'APPEND_DELTA' && idx >= prevDynamicLength;
    let background = '#f43f5e';
    let kind: 'preserved' | 'miss' | 'delta' = 'miss';
    if (isDelta) {
      background = '#f59e0b';
      kind = 'delta';
    } else if (end <= preservedTokens) {
      background = '#10b981';
      kind = 'preserved';
    } else if (start < preservedTokens) {
      kind = 'preserved';
      const pct = entry.tokens > 0 ? ((preservedTokens - start) / entry.tokens) * 100 : 0;
      background = `linear-gradient(90deg, #10b981 ${pct}%, #f43f5e ${pct}%)`;
    }
    return { entry, idx, kind, background };
  });
  const totalVizTokens = vizLayout.reduce((s, e) => s + e.tokens, 0);
  const preservedBlocks = Math.floor(preservedTokens / CACHE_BLOCK_SIZE);
  const totalBlocks = Math.ceil(totalVizTokens / CACHE_BLOCK_SIZE);

  const bestPolicy = POLICY_IDS.reduce((best, p) => {
    const hit = lastStep?.policies[p].cumulativeHitPct ?? 0;
    return hit > (lastStep?.policies[best].cumulativeHitPct ?? -1) ? p : best;
  }, POLICY_IDS[0] as (typeof POLICY_IDS)[number]);

  const hitSeries = POLICY_IDS.map((p) => ({
    label: POLICY_LABELS[p],
    color: POLICY_COLORS[p],
    points: steps.map((s) => s.policies[p].cumulativeHitPct),
  }));
  const savedSeries = POLICY_IDS.map((p) => ({
    label: POLICY_LABELS[p],
    color: POLICY_COLORS[p],
    points: steps.map((s) => s.policies[p].cumulativeSavedUsd),
  }));
  const savedMax = Math.max(1e-9, ...steps.map((s) => s.policies.dynamic_cache_aware.cumulativeSavedUsd));

  const reorder = lastDecision?.reorderCandidate ?? null;
  const winner = lastDecision?.winner ?? null;

  return (
    <section aria-label={tr(lang, 'simTitle')}>
      <div className="view-head">
        <h1>{tr(lang, 'simTitle')}</h1>
        <p>{tr(lang, 'simIntro')}</p>
      </div>

      <div className="card">
        <div className="row">
          <button type="button" className="btn btn-primary" data-testid="preset-hot" onClick={presetHot}>
            {tr(lang, 'presetHot')}
          </button>
          <button type="button" className="btn btn-danger" data-testid="preset-cold" onClick={presetCold}>
            {tr(lang, 'presetCold')}
          </button>
          <button type="button" className="btn btn-amber" data-testid="preset-shift" onClick={presetShift}>
            {tr(lang, 'presetShift')}
          </button>
          <button type="button" className="btn" data-testid="preset-replay" onClick={presetReplay}>
            {tr(lang, 'presetReplay')}
          </button>
          <button type="button" className="btn" data-testid="sim-reset" onClick={() => setEvents([])}>
            {tr(lang, 'simReset')}
          </button>
        </div>

        <div className="viz-wrap" style={{ marginTop: 18 }}>
          <div className="viz-head-labels">
            <span className="cold">{tr(lang, 'simHeadCold')}</span>
            <span className="dim mono">
              {tr(lang, 'simBlocks')}: {preservedBlocks}/{totalBlocks} × {CACHE_BLOCK_SIZE} tok
            </span>
            <span className="hot">{tr(lang, 'simTailHot')}</span>
          </div>
          <div className="viz-bar" data-testid="prefix-viz" role="group" aria-label={`${CACHE_BLOCK_SIZE}-token KV prefix visualization`}>
            {vizSegments.map(({ entry, kind, background }) => (
              <button
                key={`${entry.path}-${entry.hash}`}
                type="button"
                className={`viz-seg${kind === 'delta' ? ' seg-delta' : kind === 'miss' ? ' seg-miss' : ''}`}
                data-testid="viz-file-block"
                data-path={entry.path}
                title={`${entry.path} — ${entry.tokens.toLocaleString()} tokens — vol ${entry.volatility.toFixed(2)}`}
                style={{ background, flex: `${entry.tokens} 1 54px` }}
                onClick={() => editFile(entry.path)}
              >
                <span className="seg-name">{basename(entry.path)}</span>
                <span className="seg-tok">{entry.tokens.toLocaleString()} tok</span>
              </button>
            ))}
          </div>
          <div className="legend">
            <span>
              <span className="swatch" style={{ background: '#10b981' }} />
              {tr(lang, 'legendPreserved')}
            </span>
            <span>
              <span className="swatch" style={{ background: '#f43f5e' }} />
              {tr(lang, 'legendMiss')}
            </span>
            <span>
              <span className="swatch" style={{ background: '#f59e0b' }} />
              {tr(lang, 'legendDelta')}
            </span>
            <span className="dim">{tr(lang, 'simClickHint')}</span>
          </div>
          {events.length === 0 ? (
            <p className="muted small" style={{ marginBottom: 0 }}>
              {tr(lang, 'simNoSteps')}
            </p>
          ) : (
            <p className="small dim mono" style={{ marginBottom: 0 }}>
              {tr(lang, 'simStep')} {lastStep?.index}: {lastStep?.label} · {steps.length - 1} edit(s)
            </p>
          )}
        </div>
      </div>

      {lastStep && (
        <div className="card">
          <h3>{tr(lang, 'simPolicies')}</h3>
          <div className="grid-4">
            {POLICY_IDS.map((p) => {
              const step = lastStep.policies[p];
              const total = Math.max(1, step.totalTokens);
              const preservedPct = (step.preservedTokens / total) * 100;
              const deltaPct = Math.min(100 - preservedPct, (step.deltaTokens / total) * 100);
              const missPct = Math.max(0, 100 - preservedPct - deltaPct);
              return (
                <div key={p} className={`policy-card${p === bestPolicy && steps.length > 1 ? ' winner' : ''}`}>
                  <div className="policy-name">
                    <span className="policy-dot" style={{ background: POLICY_COLORS[p] }} />
                    {POLICY_LABELS[p]}
                    {p === bestPolicy && steps.length > 1 && <span className="badge emerald">{tr(lang, 'decWinner')}</span>}
                  </div>
                  <div className="split-bar" data-testid={`policy-bar-${p}`}>
                    <div className="split-preserved" style={{ width: `${preservedPct}%` }} title={`preserved ${step.preservedTokens}`} />
                    {deltaPct > 0 && <div className="split-delta" style={{ width: `${deltaPct}%` }} />}
                    <div className="split-miss" style={{ width: `${missPct}%` }} />
                  </div>
                  <div className="small dim">{tr(lang, 'simLastStep')}</div>
                  <div className="kv">
                    <span>✓ preserved</span>
                    <b>{num(step.preservedTokens)}</b>
                  </div>
                  <div className="kv">
                    <span>✗ miss</span>
                    <b>{num(step.missTokens)}</b>
                  </div>
                  <div className="kv">
                    <span>{tr(lang, 'simCumHit')}</span>
                    <b>{step.cumulativeHitPct.toFixed(1)}%</b>
                  </div>
                  <div className="kv">
                    <span>{tr(lang, 'simCumCost')}</span>
                    <b>{money(step.cumulativeCostUsd)}</b>
                  </div>
                  <div className="kv">
                    <span>{tr(lang, 'simCumSaved')}</span>
                    <b style={{ color: 'var(--amber)' }}>{money(step.cumulativeSavedUsd)}</b>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      <div className="card" data-testid="decision-panel">
        <h3>{tr(lang, 'simDecision')}</h3>
        {!winner ? (
          <p className="muted" style={{ margin: 0 }}>
            {lastDecision?.action === 'NO_CHANGE' ? tr(lang, 'decNoChange') : tr(lang, 'simNoSteps')}
          </p>
        ) : (
          <>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>{tr(lang, 'decAction')}</th>
                    <th>{tr(lang, 'decPreserved')}</th>
                    <th>{tr(lang, 'decImmediate')}</th>
                    <th>{tr(lang, 'decFuture')}</th>
                    <th>{tr(lang, 'decTotal')}</th>
                    <th>{tr(lang, 'decHit')}</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {lastDecision?.candidates.map((c) => (
                    <tr key={c.action} className={c.action === winner.action ? 'winner-row' : ''}>
                      <td className="mono"><b>{c.action}</b></td>
                      <td className="mono">{num(c.preservedTokens)}</td>
                      <td className="mono">{num(c.immediateMissTokens)}</td>
                      <td className="mono">{num(c.expectedMissPerEdit * (lastDecision?.horizon ?? 8))}</td>
                      <td className="mono"><b>{num(c.totalMissTokens)}</b></td>
                      <td className="mono">{c.hitPct.toFixed(1)}%</td>
                      <td>
                        {c.action === winner.action && <span className="badge emerald">{tr(lang, 'decWinner')}</span>}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className={`decision-explain${lastDecision?.reorderRejected ? ' rejected' : ''}`} role="status">
              <p style={{ margin: '0 0 6px' }}>
                {fmt(tr(lang, 'decWinnerLine'), { winner: winner.action, winnerTotal: num(winner.totalMissTokens) })}
              </p>
              {winner.action === 'APPEND_DELTA' && (
                <p style={{ margin: '0 0 6px' }}>
                  {fmt(tr(lang, 'decAppendLine'), { delta: num(lastDecision?.deltaTokens ?? 0) })}
                </p>
              )}
              {lastDecision?.reorderRejected && reorder && (
                <p style={{ margin: 0 }}>
                  {fmt(tr(lang, 'decReorderRejected'), {
                    reorderImmediate: num(reorder.immediateMissTokens),
                    reorderTotal: num(reorder.totalMissTokens),
                    winner: winner.action,
                    winnerTotal: num(winner.totalMissTokens),
                  })}
                </p>
              )}
            </div>
          </>
        )}
      </div>

      <div className="grid-2">
        <div className="card chart-card">
          <h3>{tr(lang, 'simChartHit')}</h3>
          <MultiLineChart series={hitSeries} yMax={100} yFormat={(v) => `${Math.round(v)}%`} testId="sim-chart-hit" />
          <div className="legend-inline">
            {POLICY_IDS.map((p) => (
              <span key={p}>
                <span className="swatch" style={{ background: POLICY_COLORS[p], display: 'inline-block', width: 12, height: 12, borderRadius: 3, marginRight: 6 }} />
                {POLICY_LABELS[p]}
              </span>
            ))}
          </div>
        </div>
        <div className="card chart-card">
          <h3>{tr(lang, 'simChartSaved')}</h3>
          <MultiLineChart
            series={savedSeries}
            yMax={savedMax * 1.2}
            yFormat={(v) => `$${v.toFixed(4)}`}
            testId="sim-chart-saved"
          />
          <div className="legend-inline">
            {POLICY_IDS.map((p) => (
              <span key={p} className="mono">
                {POLICY_LABELS[p]}: {money(lastStep?.policies[p].cumulativeSavedUsd ?? 0)}
              </span>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
