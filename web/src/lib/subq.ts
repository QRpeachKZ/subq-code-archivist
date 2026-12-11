import {
  cacheHitPct as hitPct,
  floorToBlock,
  savedUsd as savedFor,
  totalCostUsd,
} from './cacheMath';
import { coldToHot, estimateTokens, promptBlockForFile } from './files';
import type { ApiEndpoint, CodeFile, ReasoningEffort, Telemetry } from './types';

// BYOK client for SubQ Savant 1.4. The key lives ONLY in localStorage and is
// sent straight from the browser — there is no backend in this app.
// Hard API rules enforced here (SPEC §1): temperature is OMITTED entirely,
// reasoning effort ∈ {low, high, max}, output budget ≥ 16384 tokens.

export const SUBQ_MODEL = 'subq-savant-1.4';
export const SUBQ_RESPONSES_URL = 'https://api.subq.ai/v1/responses';
export const SUBQ_CHAT_URL = 'https://api.subq.ai/v1/chat/completions';
export const DEFAULT_ASK_TIMEOUT_MS = 120_000;
const RETRY_STATUSES = new Set([429, 502, 503, 504, 529]);

/** Redact anything that looks like an API key before it reaches the DOM/logs. */
export function redactSecrets(text: string): string {
  return text
    .replace(/\bsk-[A-Za-z0-9_-]{4,}/g, 'sk-[REDACTED]')
    .replace(/\bsubq_[A-Za-z0-9_-]{4,}/g, 'subq_[REDACTED]');
}

export interface AskRequest {
  apiKey: string;
  endpoint: ApiEndpoint;
  effort: ReasoningEffort;
  question: string;
  /** Full ordered codebase context (sent on turn 1 and on every chat turn). */
  contextText: string;
  /** [DELTA UPDATE] block appended to a frozen base prefix, when edited. */
  deltaText?: string;
  /** Responses API: reuse the frozen prefix via previous_response_id. */
  previousResponseId?: string | null;
  /** 0-based turn index within the session (derives the strategy label). */
  turn?: number;
  signal?: AbortSignal;
}

export interface StrategyArgs {
  endpoint: ApiEndpoint;
  hasPreviousResponseId: boolean;
  turn: number;
  hasDelta: boolean;
}

/**
 * Strategy label derived from endpoint + turn. Chat follow-ups resend the
 * context but hit the server-side prefix cache, so they are warm-prefix
 * reuse — never mislabelled FULL_SEND.
 */
export function deriveStrategy(args: StrategyArgs): string {
  if (args.hasDelta) {
    return args.endpoint === 'chat' && args.turn > 0
      ? 'APPEND_DELTA (chat, warm prefix)'
      : 'APPEND_DELTA';
  }
  if (args.endpoint === 'responses' && args.hasPreviousResponseId) {
    return 'NO_CHANGE (previous_response_id)';
  }
  if (args.turn > 0) {
    return args.endpoint === 'chat'
      ? 'NO_CHANGE (chat, warm prefix)'
      : 'FULL_SEND (no previous_response_id)';
  }
  return 'FULL_SEND';
}

export interface AskResult {
  answer: string;
  telemetry: Telemetry;
  responseId: string | null;
  strategy: string;
}

export function buildResponsesBody(req: AskRequest): Record<string, unknown> {
  const isFollowUp = Boolean(req.previousResponseId);
  const input = isFollowUp
    ? req.deltaText
      ? `[DELTA UPDATE]\n${req.deltaText}\n\nQuestion: ${req.question}`
      : req.question
    : `You are answering questions about a codebase that follows.\n\n${req.contextText}\n\nQuestion: ${req.question}`;
  const body: Record<string, unknown> = {
    model: SUBQ_MODEL,
    input,
    reasoning: { effort: req.effort },
    max_output_tokens: 16384,
    store: true,
  };
  if (isFollowUp) body.previous_response_id = req.previousResponseId;
  // NOTE: `temperature` is deliberately absent — the API fixes it at 1.
  return body;
}

export function buildChatBody(req: AskRequest): Record<string, unknown> {
  const userText = `${req.contextText}\n\n${
    req.deltaText ? `[DELTA UPDATE]\n${req.deltaText}\n\n` : ''
  }Question: ${req.question}`;
  return {
    model: SUBQ_MODEL,
    messages: [
      {
        role: 'system',
        content:
          'You are the Archivist: answer questions about the codebase using only the AST-stripped source provided.',
      },
      { role: 'user', content: userText },
    ],
    reasoning_effort: req.effort,
    max_tokens: 16384,
    // NOTE: `temperature` is deliberately absent — the API fixes it at 1.
  };
}

type FetchImpl = typeof fetch;
const defaultSleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

function abortError(): Error {
  const err = new Error('The operation was aborted.');
  err.name = 'AbortError';
  return err;
}

/** Parse a Retry-After header (delta-seconds or HTTP-date) into milliseconds. */
export function parseRetryAfterMs(res: Response): number | null {
  const header = res.headers.get('retry-after');
  if (!header) return null;
  const trimmed = header.trim();
  if (/^\d+$/.test(trimmed)) return Number(trimmed) * 1000;
  const when = Date.parse(trimmed);
  if (Number.isNaN(when)) return null;
  return Math.max(0, when - Date.now());
}

async function fetchWithRetry(
  url: string,
  init: RequestInit,
  fetchImpl: FetchImpl,
  sleep: (ms: number) => Promise<void>,
  maxAttempts = 3,
): Promise<Response> {
  const signal = init.signal as AbortSignal | undefined;
  const throwIfAborted = () => {
    if (signal?.aborted) throw abortError();
  };
  let lastError: unknown = null;
  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    throwIfAborted();
    let res: Response;
    try {
      res = await fetchImpl(url, init);
    } catch (err) {
      throwIfAborted();
      lastError = err;
      if (attempt === maxAttempts - 1) throw err;
      await sleep(400 * 2 ** attempt + Math.random() * 200);
      continue;
    }
    if (RETRY_STATUSES.has(res.status) && attempt < maxAttempts - 1) {
      throwIfAborted();
      const retryAfterMs = parseRetryAfterMs(res);
      await sleep(retryAfterMs ?? 500 * 2 ** attempt + Math.random() * 250);
      continue;
    }
    return res;
  }
  throw lastError instanceof Error ? lastError : new Error('SubQ request failed.');
}

function extractResponsesAnswer(data: Record<string, unknown>): string {
  if (typeof data.output_text === 'string' && data.output_text) return data.output_text;
  const output = data.output as
    | { content?: { type?: string; text?: string }[] }[]
    | undefined;
  const texts: string[] = [];
  for (const item of output ?? []) {
    for (const part of item.content ?? []) {
      if (part.text) texts.push(part.text);
    }
  }
  return texts.join('\n').trim();
}

export interface AskSubQDeps {
  fetchImpl?: FetchImpl;
  sleep?: (ms: number) => Promise<void>;
  now?: () => number;
  /** Abort the request after this many milliseconds (default 120s). */
  timeoutMs?: number;
}

export async function askSubQ(req: AskRequest, deps: AskSubQDeps = {}): Promise<AskResult> {
  const fetchImpl = deps.fetchImpl ?? fetch;
  const sleep = deps.sleep ?? defaultSleep;
  const now = deps.now ?? (() => performance.now());
  const isResponses = req.endpoint === 'responses';
  const url = isResponses ? SUBQ_RESPONSES_URL : SUBQ_CHAT_URL;
  const body = isResponses ? buildResponsesBody(req) : buildChatBody(req);
  const turn = req.turn ?? (req.previousResponseId ? 1 : 0);
  const strategy = deriveStrategy({
    endpoint: req.endpoint,
    hasPreviousResponseId: Boolean(req.previousResponseId),
    turn,
    hasDelta: Boolean(req.deltaText),
  });

  // Internal AbortController: caller signal + hard timeout both funnel here.
  const timeoutMs = deps.timeoutMs ?? DEFAULT_ASK_TIMEOUT_MS;
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  const onExternalAbort = () => controller.abort();
  if (req.signal) {
    if (req.signal.aborted) controller.abort();
    else req.signal.addEventListener('abort', onExternalAbort, { once: true });
  }

  const started = now();
  let res: Response;
  try {
    res = await fetchWithRetry(
      url,
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${req.apiKey}`,
        },
        body: JSON.stringify(body),
        signal: controller.signal,
      },
      fetchImpl,
      sleep,
    );
  } catch (err) {
    if (timedOut) {
      throw new Error(`SubQ request timed out after ${timeoutMs} ms.`);
    }
    throw err;
  } finally {
    clearTimeout(timer);
    req.signal?.removeEventListener('abort', onExternalAbort);
  }
  const latencyMs = Math.round(now() - started);

  if (!res.ok) {
    let detail = '';
    try {
      const errBody = (await res.clone().json()) as Record<string, unknown>;
      detail = redactSecrets(JSON.stringify(errBody).slice(0, 2000)).slice(0, 300);
    } catch {
      detail = '';
    }
    if (res.status === 400) {
      throw new Error(
        `SubQ rejected the request (HTTP 400). Common causes: temperature must be omitted, reasoning effort must be low/high/max. ${detail}`,
      );
    }
    if (res.status === 401 || res.status === 403) {
      throw new Error(`SubQ authentication failed (HTTP ${res.status}). Check that your BYOK key in this browser is valid. ${detail}`);
    }
    throw new Error(`SubQ request failed with HTTP ${res.status}. ${detail}`);
  }

  const data = (await res.json()) as Record<string, unknown>;
  let answer = '';
  let promptTokens = 0;
  let cachedTokens = 0;
  let completionTokens = 0;
  let responseId: string | null = null;

  const usage = (data.usage ?? {}) as Record<string, unknown>;
  if (isResponses) {
    answer = extractResponsesAnswer(data);
    responseId = typeof data.id === 'string' ? data.id : null;
    promptTokens = Number(usage.input_tokens ?? 0);
    completionTokens = Number(usage.output_tokens ?? 0);
    const details = (usage.input_tokens_details ?? {}) as Record<string, unknown>;
    cachedTokens = Number(details.cached_tokens ?? 0);
    if (data.status === 'incomplete') {
      answer += '\n\n[Warning: response hit the output budget and is incomplete — reasoning may have starved the answer.]';
    }
  } else {
    const choices = data.choices as
      | { message?: { content?: string }; finish_reason?: string }[]
      | undefined;
    answer = choices?.[0]?.message?.content ?? '';
    promptTokens = Number(usage.prompt_tokens ?? 0);
    completionTokens = Number(usage.completion_tokens ?? 0);
    const details = (usage.prompt_tokens_details ?? {}) as Record<string, unknown>;
    cachedTokens = Number(details.cached_tokens ?? 0);
    if (choices?.[0]?.finish_reason === 'length') {
      answer += '\n\n[Warning: finish_reason is "length" — the visible answer may be truncated.]';
    }
  }

  const telemetry: Telemetry = {
    prompt_tokens: promptTokens,
    cached_tokens: cachedTokens,
    cache_hit_pct: hitPct(promptTokens, cachedTokens),
    completion_tokens: completionTokens,
    latency_ms: latencyMs,
    cost_usd: totalCostUsd(promptTokens, cachedTokens, completionTokens),
    saved_usd: savedFor(cachedTokens),
    strategy,
  };
  return { answer: answer.trim() || '(empty answer from model)', telemetry, responseId, strategy };
}

// ---- offline Demo Mode (no API key) ----

export function buildContextText(files: CodeFile[]): string {
  // Built from the same per-file prompt blocks that strippedTokens counts,
  // so prompt-size accounting and block math stay consistent.
  return coldToHot(files)
    .map((f) => promptBlockForFile(f.path, f.strippedContent))
    .join('')
    .trimEnd();
}

export function buildDeltaText(files: CodeFile[], editedPaths: string[]): string {
  const edited = coldToHot(files).filter((f) => editedPaths.includes(f.path));
  return edited
    .map((f) => promptBlockForFile(f.path, f.strippedContent))
    .join('')
    .trimEnd();
}

export function buildDemoAnswer(
  files: CodeFile[],
  question: string,
  opts: { turn: number; editedPaths: string[] },
): string {
  const ordered = coldToHot(files);
  const head = ordered[0];
  const tail = ordered[ordered.length - 1];
  const totalTokens = ordered.reduce((s, f) => s + f.strippedTokens, 0);
  const preserved = floorToBlock(totalTokens);
  const symbols = ordered.flatMap((f) => f.symbols.slice(0, 2).map((s) => `${s} (${f.path})`));
  const lines = [
    `[DEMO MODE — no API key] I indexed ${ordered.length} code files and froze a Cold→Hot prefix for "${question}".`,
    ``,
    `Layout (HEAD → TAIL):`,
    ...ordered.map(
      (f, idx) =>
        `${idx === 0 ? '▸ HEAD' : idx === ordered.length - 1 ? '▸ TAIL' : '  '} ${f.path} — ${f.strippedTokens.toLocaleString()} tokens, volatility ${f.volatility.toFixed(2)}${f.symbols.length ? ` · symbols: ${f.symbols.slice(0, 3).join(', ')}` : ''}`,
    ),
    ``,
    `Cold/stable HEAD file is ${head?.path ?? '—'}; hottest TAIL file is ${tail?.path ?? '—'}, so editing the tail invalidates the least prefix. Nothing in .md/lockfiles/binaries entered the prompt.`,
    opts.turn > 0
      ? `This is turn ${opts.turn + 1}: the unchanged base prefix is reused, so the predicted 64-token block-aligned cache hit is ${preserved.toLocaleString()} cached tokens (~${totalTokens ? ((preserved / totalTokens) * 100).toFixed(1) : '0'}% of a ${totalTokens.toLocaleString()}-token prompt).`
      : `On a follow-up turn with this exact prefix, SubQ Savant 1.4 would report a ~99% cache hit: ${preserved.toLocaleString()} of ${totalTokens.toLocaleString()} prompt tokens sit in whole 64-token blocks.`,
    ...(opts.editedPaths.length
      ? [`You edited ${opts.editedPaths.join(', ')} since the freeze, so the next real turn appends a compact [DELTA UPDATE] instead of resending the base.`]
      : []),
    symbols.length ? `Symbols I can ground answers in: ${symbols.slice(0, 6).join('; ')}.` : '',
    `Add your own SubQ API key (stored only in this browser) to replace this simulation with a live Savant 1.4 answer.`,
  ];
  return lines.filter(Boolean).join('\n');
}

export function demoTelemetry(args: {
  files: CodeFile[];
  question: string;
  turn: number;
  editedPaths: string[];
}): Telemetry {
  const totalTokens = args.files.reduce((s, f) => s + f.strippedTokens, 0);
  const questionTokens = estimateTokens(args.question) + 24;
  const promptTokens = totalTokens + questionTokens;
  let cachedTokens = 0;
  let strategy = 'FULL_SEND (demo)';
  if (args.turn > 0) {
    if (args.editedPaths.length > 0) {
      const ordered = coldToHot(args.files);
      const firstEditedIdx = ordered.findIndex((f) => args.editedPaths.includes(f.path));
      const prefixBefore = ordered
        .slice(0, Math.max(0, firstEditedIdx))
        .reduce((s, f) => s + f.strippedTokens, 0);
      cachedTokens = floorToBlock(prefixBefore);
      strategy = 'APPEND_DELTA (demo)';
    } else {
      cachedTokens = floorToBlock(totalTokens);
      strategy = 'NO_CHANGE (demo, predicted)';
    }
  }
  cachedTokens = Math.min(cachedTokens, promptTokens);
  const completionTokens = 320;
  const latencyMs = 820 + ((args.question.length * 37) % 420);
  return {
    prompt_tokens: promptTokens,
    cached_tokens: cachedTokens,
    cache_hit_pct: hitPct(promptTokens, cachedTokens),
    completion_tokens: completionTokens,
    latency_ms: latencyMs,
    cost_usd: totalCostUsd(promptTokens, cachedTokens, completionTokens),
    saved_usd: savedFor(cachedTokens),
    strategy,
  };
}
