import { useEffect, useState } from 'react';
import { loadBenchmarks } from '../lib/benchmarks';
import { fmt, tr } from '../lib/i18n';
import type { BenchmarkReport, Lang } from '../lib/types';
import { HorizontalBars } from './Charts';

const CLI_SNIPPET = `# install the Python archivist (CLI + library)
pip install subq-code-archivist

# 1) index a repo: AST-strip comments/docs, freeze a Cold->Hot prefix
archivist index .

# 2) ask Savant 1.4 with prefix-cache reuse (syncs the index first)
archivist ask "Where is the cache optimizer decision made?"
archivist ask "Why was REORDER rejected on the last turn?"

# 3) replay git history across the 4 ordering policies
archivist simulate --commits 50

# extra: status, telemetry, and the full benchmark runner
archivist status
archivist metrics --limit 20
archivist benchmark`;

const POLICY_BAR_COLORS: Record<string, string> = {
  Alphabetical: '#38bdf8',
  'Naive Recency Reorder': '#f43f5e',
  'Static Churn Order': '#f59e0b',
  'Dynamic Cache-Aware': '#10b981',
};

const pct = (v: number) => `${(v * 100).toFixed(0)}%`;
const money = (v: number) => `$${v.toFixed(4)}`;

export function BenchmarkLab({ lang }: { lang: Lang }) {
  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [loadWarning, setLoadWarning] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    let cancelled = false;
    void loadBenchmarks().then(({ report: data, loadWarning: warning }) => {
      if (!cancelled) {
        setReport(data);
        setLoadWarning(warning);
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const copyCli = async () => {
    try {
      await navigator.clipboard.writeText(CLI_SNIPPET);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = CLI_SNIPPET;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
    }
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  if (!report) {
    return (
      <section aria-label={tr(lang, 'benchTitle')}>
        <div className="view-head">
          <h1>{tr(lang, 'benchTitle')}</h1>
          <p>{tr(lang, 'loadingBenchmarks')}</p>
        </div>
      </section>
    );
  }

  const h = report.hypothesis;

  return (
    <section aria-label={tr(lang, 'benchTitle')} data-testid="bench-root">
      <div className="view-head">
        <h1>{tr(lang, 'benchTitle')}</h1>
        <p>{tr(lang, 'benchIntro')}</p>
      </div>

      {loadWarning && (
        <div className="notice amber" role="status" data-testid="bench-load-warning">
          {loadWarning}
        </div>
      )}

      <div className="card">
        <div className="row">
          {report.is_sample ? (
            <span className="badge amber badge-wrap" data-testid="bench-sample-badge">
              {tr(lang, 'benchSample')}
            </span>
          ) : (
            <span className="badge emerald">{tr(lang, 'benchLive')}</span>
          )}
          <span className="badge">{report.model}</span>
          <span className="badge">{`KV blocks: ${report.cache_block_tokens} tok`}</span>
          <span className="badge">{`${tr(lang, 'benchGenerated')}: ${report.generated_at}`}</span>
        </div>

        <div className="grid-2" style={{ marginTop: 14 }}>
          <div>
            <h3 style={{ marginBottom: 4 }}>{tr(lang, 'benchVerdictCard')}</h3>
            <div className="small dim mono">{tr(lang, 'benchWinner')}</div>
            <div style={{ fontSize: 20, fontWeight: 800, color: 'var(--emerald-bright)' }}>{h.winner}</div>
            <div className="small dim mono" style={{ marginTop: 8 }}>
              {tr(lang, 'benchRunnerUp')}
            </div>
            <div className="muted">{h.runner_up}</div>
            <p className="muted" style={{ marginBottom: 0 }}>
              {h.question}
            </p>
          </div>
          <div>
            <div className="row" style={{ justifyContent: 'space-between' }}>
              <span className="mono small muted">Full-Context AST</span>
              <span className="verdict-score">{pct(h.full_context_accuracy)}</span>
            </div>
            <div className="bar-track">
              <div className="bar-fill" style={{ width: `${h.full_context_accuracy * 100}%` }} />
            </div>
            <div className="row" style={{ justifyContent: 'space-between', marginTop: 14 }}>
              <span className="mono small muted">BM25 Chunked RAG</span>
              <span className="mono" style={{ fontSize: 20, fontWeight: 700, color: 'var(--muted)' }}>
                {pct(h.bm25_accuracy)}
              </span>
            </div>
            <div className="bar-track">
              <div className="bar-fill amber" style={{ width: `${h.bm25_accuracy * 100}%` }} />
            </div>
            <p className="mono small" style={{ color: 'var(--amber)', marginBottom: 0 }}>
              {fmt(tr(lang, 'benchAccuracyGap'), {})}: +{h.accuracy_delta_points} pts
            </p>
          </div>
        </div>
        <p className="muted" style={{ marginBottom: 0 }}>
          {h.verdict}
        </p>
      </div>

      <div className="card">
        <h3>{tr(lang, 'benchAccuracyTable')}</h3>
        <div className="table-wrap">
          <table data-testid="bench-accuracy-table">
            <thead>
              <tr>
                <th>{tr(lang, 'benchRepo')}</th>
                <th>{tr(lang, 'benchLanguage')}</th>
                <th>{tr(lang, 'benchQuestions')}</th>
                <th>{tr(lang, 'benchFull')}</th>
                <th>{tr(lang, 'benchBm25')}</th>
                <th>{tr(lang, 'benchLatency')} (full / bm25)</th>
              </tr>
            </thead>
            <tbody>
              {report.benchmarks.map((row) => (
                <tr key={row.repo}>
                  <td className="mono">{row.repo}</td>
                  <td>{row.language}</td>
                  <td className="mono">{row.questions}</td>
                  <td className="mono">
                    <span className="acc-bar">
                      <span className="acc-fill" style={{ display: 'block', width: `${row.full_context_accuracy * 100}%` }} />
                    </span>
                    {pct(row.full_context_accuracy)}
                  </td>
                  <td className="mono">
                    <span className="acc-bar">
                      <span className="acc-fill bm25" style={{ display: 'block', width: `${row.bm25_accuracy * 100}%` }} />
                    </span>
                    {pct(row.bm25_accuracy)}
                  </td>
                  <td className="mono">
                    {row.full_context_latency_ms.toLocaleString()} / {row.bm25_latency_ms.toLocaleString()} ms
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3>{tr(lang, 'benchStripping')}</h3>
          {report.comment_stripping.map((row) => (
            <div key={row.repo} style={{ marginBottom: 12 }}>
              <div className="row" style={{ justifyContent: 'space-between' }}>
                <span className="mono small">{row.repo}</span>
                <span className="mono small" style={{ color: 'var(--amber)' }}>
                  −{row.saved_pct.toFixed(1)}%
                </span>
              </div>
              <div className="bar-track" style={{ marginTop: 4 }}>
                <div className="bar-fill amber" style={{ width: `${row.saved_pct}%` }} />
              </div>
              <div className="small dim mono">
                {row.raw_tokens.toLocaleString()} → {row.stripped_tokens.toLocaleString()} tok
              </div>
            </div>
          ))}
        </div>

        <div className="card">
          <h3>{tr(lang, 'benchCli')}</h3>
          <pre className="cli-box" data-testid="cli-snippet">
            {CLI_SNIPPET}
          </pre>
          <div className="row" style={{ marginTop: 12 }}>
            <button type="button" className="btn btn-primary btn-sm" data-testid="copy-cli-btn" onClick={() => void copyCli()}>
              {copied ? tr(lang, 'benchCopied') : tr(lang, 'benchCopy')}
            </button>
          </div>
        </div>
      </div>

      <div className="card">
        <h3>{tr(lang, 'benchTelemetry')}</h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>turn</th>
                <th>prompt_tokens</th>
                <th>{tr(lang, 'benchCachedCol')}</th>
                <th>cache_hit_pct</th>
                <th>latency_ms (avg)</th>
                <th>{tr(lang, 'benchCostCol')}</th>
                <th>saved_usd</th>
              </tr>
            </thead>
            <tbody>
              {report.subq_telemetry.map((row) => (
                <tr key={row.label}>
                  <td>{row.label}</td>
                  <td className="mono">{row.prompt_tokens.toLocaleString()}</td>
                  <td className="mono" style={{ color: row.cached_tokens > 0 ? 'var(--emerald-bright)' : undefined }}>
                    {row.cached_tokens.toLocaleString()}
                  </td>
                  <td className="mono">{row.cache_hit_pct.toFixed(1)}%</td>
                  <td className="mono">{row.latency_ms_avg.toLocaleString()}</td>
                  <td className="mono">{money(row.cost_usd)}</td>
                  <td className="mono" style={{ color: 'var(--amber)' }}>
                    {money(row.saved_usd)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card chart-card">
        <h3>{tr(lang, 'benchSimulation')}</h3>
        <p className="muted small" style={{ marginTop: 0 }}>
          {report.simulation.note}
        </p>
        <HorizontalBars
          testId="bench-sim-chart"
          rows={report.simulation.policies.map((p) => ({
            label: p.policy,
            value: p.cumulative_hit_pct,
            color: POLICY_BAR_COLORS[p.policy] ?? '#38bdf8',
            display: `${p.cumulative_hit_pct.toFixed(1)}% · ${money(p.total_cost_usd)}`,
          }))}
        />
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>policy</th>
                <th>cumulative_hit_pct</th>
                <th>total_cost_usd</th>
                <th>saved_usd</th>
                <th>total_miss_tokens</th>
              </tr>
            </thead>
            <tbody>
              {report.simulation.policies.map((p) => (
                <tr key={p.policy} className={p.policy === 'Dynamic Cache-Aware' ? 'winner-row' : ''}>
                  <td className="mono">{p.policy}</td>
                  <td className="mono">{p.cumulative_hit_pct.toFixed(1)}%</td>
                  <td className="mono">{money(p.total_cost_usd)}</td>
                  <td className="mono">{money(p.saved_usd)}</td>
                  <td className="mono">{p.total_miss_tokens.toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
