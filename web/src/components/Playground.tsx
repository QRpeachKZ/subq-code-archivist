import { useMemo, useRef, useState } from 'react';
import { parseDemoRepo } from '../lib/demoRepo';
import { coldToHot, parseRawEntries, promptTokensForFile, simpleHash } from '../lib/files';
import { fetchGitHubRepo } from '../lib/github';
import { fmt, tr } from '../lib/i18n';
import {
  askSubQ,
  buildContextText,
  buildDeltaText,
  buildDemoAnswer,
  demoTelemetry,
  redactSecrets,
} from '../lib/subq';
import type { ApiEndpoint, CodeFile, Lang, ReasoningEffort, Telemetry } from '../lib/types';
import { API_KEY_STORAGE_KEY, CACHE_BLOCK_SIZE, MAX_CONTEXT_TOKENS } from '../lib/types';

const money = (v: number) => `$${v.toFixed(6)}`;

export function Playground({ lang }: { lang: Lang }) {
  const [files, setFiles] = useState<CodeFile[]>(() => parseDemoRepo().files);
  const [excludedCount, setExcludedCount] = useState<number>(() => parseDemoRepo().excludedCount);
  const [excludedPaths, setExcludedPaths] = useState<string[]>(() => parseDemoRepo().excludedPaths);
  const [sourceLabel, setSourceLabel] = useState('built-in demo repo');
  const [repoInput, setRepoInput] = useState('QRpeachKZ/subq-code-archivist');
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const [expandedPath, setExpandedPath] = useState<string | null>(null);
  const [editingPath, setEditingPath] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState('');

  const [apiKey, setApiKey] = useState<string>(() => {
    try {
      return localStorage.getItem(API_KEY_STORAGE_KEY) ?? '';
    } catch {
      return '';
    }
  });
  const [keySaved, setKeySaved] = useState(false);
  const [showKey, setShowKey] = useState(false);
  const [endpoint, setEndpoint] = useState<ApiEndpoint>('responses');
  const [effort, setEffort] = useState<ReasoningEffort>('high');

  const [question, setQuestion] = useState('');
  const [asking, setAsking] = useState(false);
  const [answer, setAnswer] = useState('');
  const [telemetry, setTelemetry] = useState<Telemetry | null>(null);
  const [turns, setTurns] = useState(0);
  const [previousResponseId, setPreviousResponseId] = useState<string | null>(null);
  const [baseSent, setBaseSent] = useState(false);
  const [editedPaths, setEditedPaths] = useState<string[]>([]);
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const ordered = useMemo(() => coldToHot(files), [files]);
  const rawTotal = ordered.reduce((s, f) => s + f.rawTokens, 0);
  const strippedTotal = ordered.reduce((s, f) => s + f.strippedTokens, 0);
  const savedTokens = Math.max(0, rawTotal - strippedTotal);
  const savedPct = rawTotal > 0 ? (savedTokens / rawTotal) * 100 : 0;
  const windowPct = (strippedTotal / MAX_CONTEXT_TOKENS) * 100;
  const windowPctLabel =
    windowPct >= 0.01 ? `${windowPct.toFixed(2)}%` : `${windowPct.toFixed(4)}%`;

  const resetAskState = () => {
    setAnswer('');
    setTelemetry(null);
    setTurns(0);
    setPreviousResponseId(null);
    setBaseSent(false);
    setEditedPaths([]);
    setEditingPath(null);
    setExpandedPath(null);
  };

  const loadDemo = () => {
    const parsed = parseDemoRepo();
    setFiles(parsed.files);
    setExcludedCount(parsed.excludedCount);
    setExcludedPaths(parsed.excludedPaths);
    setSourceLabel('built-in demo repo');
    setError('');
    setNotice('');
    resetAskState();
  };

  const loadGitHub = async () => {
    setBusy(tr(lang, 'pgFetching'));
    setError('');
    setNotice('');
    try {
      const result = await fetchGitHubRepo(repoInput, {
        onProgress: (done, total) => setBusy(`${tr(lang, 'pgFetching')} ${done}/${total}`),
      });
      setFiles(result.files);
      setExcludedCount(result.excludedCount);
      setExcludedPaths([]);
      setSourceLabel(`${result.repo.owner}/${result.repo.repo}`);
      const notes: string[] = [];
      if (result.truncated) notes.push(`Capped at 40 files for unauthenticated GitHub rate limits.`);
      if (result.treeTruncated) notes.push(`GitHub marked the tree as truncated.`);
      if (result.skippedCount > 0) notes.push(`${result.skippedCount} raw files could not be fetched and were skipped.`);
      setNotice(notes.join(' '));
      resetAskState();
    } catch (err) {
      setError(redactSecrets(err instanceof Error ? err.message : String(err)));
    } finally {
      setBusy('');
    }
  };

  const loadLocalFiles = async (fileList: FileList | File[]) => {
    const list = Array.from(fileList);
    if (list.length === 0) return;
    setBusy(tr(lang, 'loading'));
    setError('');
    try {
      const entries = await Promise.all(
        list.map(async (file) => ({
          path: (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name,
          content: file.size <= 1_000_000 ? await file.text() : '',
        })),
      );
      const usable = entries.filter((e) => e.content.length > 0);
      const parsed = parseRawEntries(usable);
      setFiles(parsed.files);
      setExcludedCount(parsed.excludedCount + (entries.length - usable.length));
      setExcludedPaths(parsed.excludedPaths);
      setSourceLabel(list.length === 1 ? (list[0]?.name ?? 'local file') : `${list.length} local files`);
      resetAskState();
      setNotice('');
    } catch (err) {
      setError(redactSecrets(err instanceof Error ? err.message : String(err)));
    } finally {
      setBusy('');
    }
  };

  const saveKey = () => {
    try {
      if (apiKey.trim()) localStorage.setItem(API_KEY_STORAGE_KEY, apiKey.trim());
      else localStorage.removeItem(API_KEY_STORAGE_KEY);
    } catch {
      /* storage unavailable — key stays in component state for this session */
    }
    setKeySaved(true);
  };

  const clearKey = () => {
    setApiKey('');
    setKeySaved(false);
    try {
      localStorage.removeItem(API_KEY_STORAGE_KEY);
    } catch {
      /* ignore */
    }
  };

  const startEdit = (file: CodeFile) => {
    setEditingPath(file.path);
    setEditDraft(file.strippedContent);
  };

  const saveEdit = () => {
    if (!editingPath) return;
    const path = editingPath;
    setFiles((prev) =>
      prev.map((f) =>
        f.path === path
          ? {
              ...f,
              rawContent: editDraft,
              strippedContent: editDraft,
              rawTokens: promptTokensForFile(path, editDraft),
              strippedTokens: promptTokensForFile(path, editDraft),
              volatility: Math.min(1.2, f.volatility + 0.22),
              hash: simpleHash(editDraft),
            }
          : f,
      ),
    );
    setEditedPaths((prev) => (prev.includes(path) ? prev : [...prev, path]));
    setEditingPath(null);
    setNotice(tr(lang, 'pgEditedNote'));
  };

  const ask = async () => {
    const q = question.trim();
    if (!q || asking) return;
    setAsking(true);
    setError('');
    try {
      if (apiKey.trim()) {
        const deltaText = editedPaths.length ? buildDeltaText(files, editedPaths) : undefined;
        const controller = new AbortController();
        abortRef.current = controller;
        const timer = setTimeout(() => controller.abort(), 60_000);
        try {
          const result = await askSubQ({
            apiKey: apiKey.trim(),
            endpoint,
            effort,
            question: q,
            contextText: buildContextText(files),
            deltaText,
            turn: turns,
            previousResponseId:
              endpoint === 'responses' && previousResponseId !== null ? previousResponseId : null,
            signal: controller.signal,
          });
          setAnswer(result.answer);
          setTelemetry(result.telemetry);
          if (result.responseId) setPreviousResponseId(result.responseId);
          setNotice('');
        } finally {
          clearTimeout(timer);
          if (abortRef.current === controller) abortRef.current = null;
        }
      } else {
        await new Promise<void>((r) => setTimeout(r, 450));
        const tel = demoTelemetry({ files, question: q, turn: turns, editedPaths });
        setAnswer(buildDemoAnswer(files, q, { turn: turns, editedPaths }));
        setTelemetry(tel);
      }
      setBaseSent(true);
      setTurns((t) => t + 1);
      setEditedPaths([]);
    } catch (err) {
      setError(redactSecrets(err instanceof Error ? err.message : String(err)));
    } finally {
      setAsking(false);
    }
  };

  const sessionHint = !apiKey.trim()
    ? `demo · turn ${turns + 1}`
    : editedPaths.length > 0 && baseSent
      ? '[DELTA UPDATE] queued'
      : previousResponseId !== null
        ? 'previous_response_id reuse'
        : baseSent && endpoint === 'chat'
          ? 'chat warm-prefix reuse'
          : baseSent
            ? 'full cold send (no response id)'
            : 'full cold send';

  return (
    <section aria-label={tr(lang, 'pgTitle')}>
      <div className="view-head">
        <h1>{tr(lang, 'pgTitle')}</h1>
        <p>{tr(lang, 'pgIntro')}</p>
      </div>

      {error && (
        <div className="alert" role="alert" data-testid="playground-error">
          <strong>{tr(lang, 'errorTitle')}:</strong> {error}
        </div>
      )}
      {notice && (
        <div className="notice amber" role="status">
          {notice}
        </div>
      )}

      <div className="card">
        <div className="row">
          <button type="button" className="btn btn-primary" data-testid="demo-load-btn" onClick={loadDemo}>
            {tr(lang, 'pgLoadDemo')}
          </button>
          <span className="badge sky">{sourceLabel}</span>
          {busy && <span className="mono small muted">{busy}</span>}
        </div>

        <div className="grid-2" style={{ marginTop: 16 }}>
          <div>
            <label className="field-label" htmlFor="repo-input">
              {tr(lang, 'pgRepoLabel')}
            </label>
            <div className="row">
              <input
                id="repo-input"
                data-testid="repo-input"
                className="input"
                style={{ flex: '1 1 220px' }}
                value={repoInput}
                onChange={(e) => setRepoInput(e.target.value)}
                placeholder={tr(lang, 'pgRepoPlaceholder')}
              />
              <button
                type="button"
                className="btn"
                data-testid="repo-load-btn"
                onClick={() => void loadGitHub()}
                disabled={Boolean(busy)}
              >
                {tr(lang, 'pgLoadRepo')}
              </button>
            </div>
            <p className="small dim" style={{ marginTop: 8 }}>
              Try <span className="mono">psf/requests</span>, <span className="mono">pallets/flask</span>, or{' '}
              <span className="mono">QRpeachKZ/subq-code-archivist</span>. Unauthenticated GitHub allows ~60
              requests/hour; raw fetches are concurrency-capped at 6.
            </p>
          </div>

          <div
            className={`dropzone${dragActive ? ' active' : ''}`}
            data-testid="dropzone"
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              void loadLocalFiles(e.dataTransfer.files);
            }}
          >
            <p style={{ margin: '2px 0 10px' }}>{dragActive ? tr(lang, 'pgDropActive') : tr(lang, 'pgDrop')}</p>
            <label className="btn" htmlFor="local-files-input" style={{ display: 'inline-block' }}>
              {tr(lang, 'pgLocal')}
            </label>
            <input
              id="local-files-input"
              data-testid="local-files-input"
              type="file"
              multiple
              hidden
              ref={(el) => {
                folderInputRef.current = el;
                el?.setAttribute('webkitdirectory', '');
              }}
              onChange={(e) => {
                if (e.target.files) void loadLocalFiles(e.target.files);
                e.target.value = '';
              }}
            />
          </div>
        </div>
      </div>

      <div className="card">
        <h3>{tr(lang, 'pgColdHot')}</h3>
        <div className="row">
          <span className="badge emerald">{tr(lang, 'pgHead')}</span>
          <span className="dim mono small">→</span>
          <span className="badge crimson">{tr(lang, 'pgTail')}</span>
          <span className="badge">{`${ordered.length} ${tr(lang, 'pgFilesIndexed')}`}</span>
          <span className="badge amber">{`${excludedCount} ${tr(lang, 'pgExcluded')}`}</span>
          {editedPaths.length > 0 && (
            <span className="badge amber">{`[DELTA] ${editedPaths.join(', ')}`}</span>
          )}
        </div>

        <div className="stat-grid">
          <div className="stat">
            <div className="stat-label">{tr(lang, 'pgRawTokens')}</div>
            <div className="stat-value">{rawTotal.toLocaleString()}</div>
          </div>
          <div className="stat">
            <div className="stat-label">{tr(lang, 'pgStrippedTokens')}</div>
            <div className="stat-value emerald">{strippedTotal.toLocaleString()}</div>
          </div>
          <div className="stat">
            <div className="stat-label">{tr(lang, 'pgTokensSaved')}</div>
            <div className="stat-value amber">
              {savedTokens.toLocaleString()} <span className="small">({savedPct.toFixed(1)}%)</span>
            </div>
          </div>
          <div className="stat">
            <div className="stat-label">{tr(lang, 'pgContextWindow')}</div>
            <div className="stat-value">{windowPctLabel}</div>
            <div className="stat-sub">{tr(lang, 'pgOfWindow')}</div>
          </div>
        </div>
        <div className="bar-track" style={{ marginTop: 12 }} role="progressbar" aria-valuenow={Math.round(windowPct * 1000) / 1000} aria-valuemin={0} aria-valuemax={100}>
          <div className="bar-fill" style={{ width: `${Math.max(0.5, Math.min(100, windowPct))}%` }} />
        </div>

        {excludedPaths.length > 0 && (
          <p className="small dim mono" style={{ marginTop: 10 }}>
            excluded: {excludedPaths.slice(0, 8).join(' · ')}
            {excludedPaths.length > 8 ? ` · +${excludedPaths.length - 8}` : ''}
          </p>
        )}

        {ordered.length === 0 ? (
          <p className="muted" style={{ marginTop: 14 }}>
            {tr(lang, 'pgNoFiles')}
          </p>
        ) : (
          <div className="file-list" data-testid="file-list">
            {ordered.map((file, idx) => {
              const fileSaved = Math.max(0, file.rawTokens - file.strippedTokens);
              const isOpen = expandedPath === file.path;
              const isEditing = editingPath === file.path;
              return (
                <div
                  key={file.path}
                  className={`file-row${idx === 0 ? ' head' : idx === ordered.length - 1 ? ' tail' : ''}`}
                  data-testid="file-row"
                >
                  <div className="file-main">
                    <span className="file-path">{file.path}</span>
                    {idx === 0 && <span className="badge emerald">{tr(lang, 'pgHead')}</span>}
                    {idx === ordered.length - 1 && ordered.length > 1 && (
                      <span className="badge crimson">{tr(lang, 'pgTail')}</span>
                    )}
                    <span className="badge">{file.language}</span>
                    <span className="file-meta">
                      {file.strippedTokens.toLocaleString()} tok
                      {fileSaved > 0 ? ` · −${fileSaved.toLocaleString()}` : ''} · vol{' '}
                      {file.volatility.toFixed(2)} · #{file.hash.slice(0, 8)}
                    </span>
                    <span className="vol-track" aria-hidden="true">
                      <span
                        className="vol-fill"
                        style={{
                          display: 'block',
                          width: `${Math.min(100, file.volatility * 100)}%`,
                          background: file.volatility > 0.7 ? 'var(--crimson)' : file.volatility > 0.4 ? 'var(--amber)' : 'var(--emerald)',
                        }}
                      />
                    </span>
                    <span style={{ flex: 1 }} />
                    <button
                      type="button"
                      className="btn btn-sm"
                      data-testid="file-toggle"
                      aria-expanded={isOpen}
                      onClick={() => setExpandedPath(isOpen ? null : file.path)}
                    >
                      {'< preview />'}
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm btn-amber"
                      data-testid="file-edit-btn"
                      onClick={() => startEdit(file)}
                    >
                      {tr(lang, 'pgEdit')}
                    </button>
                  </div>
                  {file.symbols.length > 0 && (
                    <div className="small dim mono" style={{ marginTop: 4 }}>
                      {tr(lang, 'pgSymbols')}: {file.symbols.slice(0, 6).join(', ')}
                    </div>
                  )}
                  {isOpen && !isEditing && (
                    <pre className="code-preview" data-testid="code-preview">
                      {file.strippedContent}
                    </pre>
                  )}
                  {isEditing && (
                    <div style={{ marginTop: 10 }}>
                      <textarea
                        className="textarea"
                        data-testid="edit-textarea"
                        value={editDraft}
                        onChange={(e) => setEditDraft(e.target.value)}
                        rows={10}
                      />
                      <div className="row" style={{ marginTop: 8 }}>
                        <button type="button" className="btn btn-sm btn-primary" data-testid="edit-save-btn" onClick={saveEdit}>
                          {tr(lang, 'pgSaveEdit')}
                        </button>
                        <button type="button" className="btn btn-sm" onClick={() => setEditingPath(null)}>
                          {tr(lang, 'pgCancel')}
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      <div className="grid-2">
        <div className="card">
          <h3>{tr(lang, 'pgKeyTitle')}</h3>
          <p className="small muted" style={{ marginTop: 0 }}>
            {tr(lang, 'pgKeyNote')}
          </p>
          <label className="field-label" htmlFor="api-key-input">
            SUBQ_API_KEY
          </label>
          <div className="row">
            <input
              id="api-key-input"
              data-testid="api-key-input"
              className="input mono"
              style={{ flex: '1 1 200px' }}
              type={showKey ? 'text' : 'password'}
              autoComplete="off"
              value={apiKey}
              onChange={(e) => {
                setApiKey(e.target.value);
                setKeySaved(false);
              }}
              placeholder={tr(lang, 'pgKeyPlaceholder')}
            />
            <button type="button" className="btn btn-sm" onClick={() => setShowKey((s) => !s)}>
              {showKey ? '••••' : 'show'}
            </button>
            <button type="button" className="btn btn-sm btn-primary" data-testid="api-key-save" onClick={saveKey}>
              {tr(lang, 'pgKeySave')}
            </button>
            <button type="button" className="btn btn-sm btn-danger" onClick={clearKey}>
              {tr(lang, 'pgKeyClear')}
            </button>
          </div>
          {keySaved && apiKey.trim() && (
            <p className="small" style={{ color: 'var(--emerald-bright)', marginBottom: 0 }}>
              {tr(lang, 'pgKeySaved')}
            </p>
          )}
          <div className="grid-2" style={{ marginTop: 14 }}>
            <div>
              <label className="field-label" htmlFor="endpoint-select">
                {tr(lang, 'pgEndpoint')}
              </label>
              <select
                id="endpoint-select"
                data-testid="endpoint-select"
                className="select"
                value={endpoint}
                onChange={(e) => setEndpoint(e.target.value as ApiEndpoint)}
              >
                <option value="responses">POST /v1/responses</option>
                <option value="chat">POST /v1/chat/completions</option>
              </select>
            </div>
            <div>
              <label className="field-label" htmlFor="effort-select">
                {tr(lang, 'pgEffort')}
              </label>
              <select
                id="effort-select"
                data-testid="effort-select"
                className="select"
                value={effort}
                onChange={(e) => setEffort(e.target.value as ReasoningEffort)}
              >
                <option value="low">low</option>
                <option value="high">high</option>
                <option value="max">max</option>
              </select>
            </div>
          </div>
          <p className="small dim mono" style={{ marginBottom: 0 }}>
            {tr(lang, 'pgModelNote')}
          </p>
        </div>

        <div className="card">
          <h3>{tr(lang, 'pgTelemetry')}</h3>
          {!apiKey.trim() && <p className="small muted">{tr(lang, 'pgDemoNoKey')}</p>}
          {telemetry ? (
            <>
              <div className="hud-grid" data-testid="telemetry-hud">
                <div className="stat">
                  <div className="stat-label">{tr(lang, 'telPrompt')}</div>
                  <div className="stat-value">{telemetry.prompt_tokens.toLocaleString()}</div>
                </div>
                <div className="stat">
                  <div className="stat-label">{tr(lang, 'telCached')}</div>
                  <div className="stat-value emerald" data-testid="telemetry-cached">
                    {telemetry.cached_tokens.toLocaleString()}
                  </div>
                </div>
                <div className="stat">
                  <div className="stat-label">{tr(lang, 'telHit')}</div>
                  <div className="stat-value emerald">{telemetry.cache_hit_pct.toFixed(1)}%</div>
                </div>
                <div className="stat">
                  <div className="stat-label">{tr(lang, 'telLatency')}</div>
                  <div className="stat-value">{telemetry.latency_ms.toLocaleString()} ms</div>
                </div>
                <div className="stat">
                  <div className="stat-label">{tr(lang, 'telCost')}</div>
                  <div className="stat-value">{money(telemetry.cost_usd)}</div>
                </div>
                <div className="stat">
                  <div className="stat-label">{tr(lang, 'telSaved')}</div>
                  <div className="stat-value amber">{money(telemetry.saved_usd)}</div>
                </div>
              </div>
              <div className="bar-track" style={{ marginTop: 12 }}>
                <div className="bar-fill" style={{ width: `${Math.min(100, telemetry.cache_hit_pct)}%` }} />
              </div>
              <p className="small mono muted" style={{ marginBottom: 0 }}>
                {tr(lang, 'telStrategy')}: <b>{telemetry.strategy}</b> ·{' '}
                {fmt(tr(lang, 'telBlocks'), {
                  blocks: Math.floor(telemetry.cached_tokens / CACHE_BLOCK_SIZE).toLocaleString(),
                })}
                {previousResponseId ? ` · response ${previousResponseId.slice(0, 18)}…` : ''}
              </p>
            </>
          ) : (
            <p className="small dim mono" style={{ margin: 0 }}>
              prompt_tokens · cached_tokens · cache_hit_pct · latency_ms · cost_usd · saved_usd — ask a question to populate the HUD.
            </p>
          )}
        </div>
      </div>

      <div className="card">
        <h3>{tr(lang, 'pgAskTitle')}</h3>
        <label className="field-label" htmlFor="ask-input">
          {tr(lang, 'pgAskTitle')}
        </label>
        <textarea
          id="ask-input"
          data-testid="ask-input"
          className="textarea"
          rows={3}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder={tr(lang, 'pgQuestionPlaceholder')}
        />
        <div className="row" style={{ marginTop: 10 }}>
          <button
            type="button"
            className="btn btn-primary"
            data-testid="ask-button"
            onClick={() => void ask()}
            disabled={asking || !question.trim() || ordered.length === 0}
          >
            {asking ? tr(lang, 'pgAsking') : tr(lang, 'pgAsk')}
          </button>
          <span className="small dim mono">{sessionHint}</span>
        </div>
        {answer && (
          <div style={{ marginTop: 16 }}>
            <h3>{tr(lang, 'pgAnswer')}</h3>
            <article className="answer-box" data-testid="answer-panel">
              {answer}
            </article>
          </div>
        )}
      </div>
    </section>
  );
}
