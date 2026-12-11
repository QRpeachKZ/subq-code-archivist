import { describe, expect, it, vi } from 'vitest';
import {
  askSubQ,
  buildChatBody,
  buildResponsesBody,
  demoTelemetry,
  deriveStrategy,
  parseRetryAfterMs,
  redactSecrets,
  type AskRequest,
} from './subq';
import { parseDemoRepo } from './demoRepo';

const baseReq: AskRequest = {
  apiKey: 'sk-test',
  endpoint: 'responses',
  effort: 'high',
  question: 'Why?',
  contextText: '// ===== a.ts =====\nconst a = 1;',
};

describe('SubQ request bodies obey the hard API rules', () => {
  it('Responses: no temperature, reasoning.effort, output budget ≥16384', () => {
    const body = buildResponsesBody(baseReq);
    expect(body).not.toHaveProperty('temperature');
    expect(body.model).toBe('subq-savant-1.4');
    expect(body.reasoning).toEqual({ effort: 'high' });
    expect(body.max_output_tokens).toBeGreaterThanOrEqual(16384);
    expect(JSON.stringify(body)).not.toContain('temperature');
  });

  it('Responses follow-up reuses previous_response_id with only the question', () => {
    const body = buildResponsesBody({ ...baseReq, previousResponseId: 'resp_123' });
    expect(body.previous_response_id).toBe('resp_123');
    expect(body.input).toBe('Why?');
  });

  it('Responses delta follow-up appends [DELTA UPDATE] to the frozen prefix', () => {
    const body = buildResponsesBody({
      ...baseReq,
      previousResponseId: 'resp_123',
      deltaText: '// updated: a.ts\nconst a = 2;',
    });
    expect(String(body.input)).toContain('[DELTA UPDATE]');
    expect(String(body.input)).toContain('const a = 2;');
    expect(body).not.toHaveProperty('temperature');
  });

  it('Chat: reasoning_effort field, no temperature, output budget ≥16384', () => {
    const body = buildChatBody({ ...baseReq, endpoint: 'chat', effort: 'max' });
    expect(body).not.toHaveProperty('temperature');
    expect(body.reasoning_effort).toBe('max');
    expect(Number(body.max_tokens)).toBeGreaterThanOrEqual(16384);
    const messages = body.messages as { content: string }[];
    expect(messages[1]?.content).toContain('const a = 1;');
  });
});

describe('askSubQ', () => {
  it('parses Responses usage (input_tokens_details.cached_tokens) into telemetry', async () => {
    const fetchImpl = vi.fn(async () =>
      new Response(
        JSON.stringify({
          id: 'resp_abc',
          status: 'completed',
          output: [{ content: [{ type: 'output_text', text: 'the answer' }] }],
          usage: {
            input_tokens: 10000,
            output_tokens: 500,
            input_tokens_details: { cached_tokens: 9984 },
          },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      ),
    ) as unknown as typeof fetch;
    const result = await askSubQ(baseReq, { fetchImpl, sleep: async () => {}, now: () => 100 });
    expect(result.answer).toBe('the answer');
    expect(result.responseId).toBe('resp_abc');
    expect(result.telemetry.cached_tokens).toBe(9984);
    expect(result.telemetry.cache_hit_pct).toBeCloseTo(99.84, 1);
    expect(result.telemetry.saved_usd).toBeGreaterThan(0);
  });

  it('retries 429/503 with backoff before succeeding', async () => {
    let calls = 0;
    const fetchImpl = vi.fn(async () => {
      calls += 1;
      if (calls === 1) return new Response('rate limited', { status: 429 });
      return new Response(
        JSON.stringify({
          choices: [{ message: { content: 'ok', finish_reason: 'stop' } }],
          usage: { prompt_tokens: 640, completion_tokens: 64, prompt_tokens_details: { cached_tokens: 640 } },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      );
    }) as unknown as typeof fetch;
    const result = await askSubQ(
      { ...baseReq, endpoint: 'chat' },
      { fetchImpl, sleep: async () => {} },
    );
    expect(calls).toBe(2);
    expect(result.answer).toBe('ok');
    expect(result.telemetry.cache_hit_pct).toBe(100);
  });

  it('surfaces HTTP 400 guidance (temperature / effort rules)', async () => {
    const fetchImpl = vi.fn(async () =>
      new Response(JSON.stringify({ error: { message: 'unsupported_value' } }), { status: 400 }),
    ) as unknown as typeof fetch;
    await expect(
      askSubQ(baseReq, { fetchImpl, sleep: async () => {} }),
    ).rejects.toThrow(/HTTP 400/);
  });
});

describe('deriveStrategy (endpoint + turn aware)', () => {
  it('chat follow-ups are warm-prefix reuse, never FULL_SEND', () => {
    expect(deriveStrategy({ endpoint: 'chat', hasPreviousResponseId: false, turn: 2, hasDelta: false }))
      .toContain('warm prefix');
    expect(deriveStrategy({ endpoint: 'chat', hasPreviousResponseId: false, turn: 2, hasDelta: false }))
      .not.toContain('FULL_SEND');
    expect(deriveStrategy({ endpoint: 'chat', hasPreviousResponseId: false, turn: 0, hasDelta: false }))
      .toBe('FULL_SEND');
    expect(deriveStrategy({ endpoint: 'chat', hasPreviousResponseId: false, turn: 3, hasDelta: true }))
      .toContain('APPEND_DELTA');
  });

  it('responses follow-ups label previous_response_id reuse and deltas', () => {
    expect(deriveStrategy({ endpoint: 'responses', hasPreviousResponseId: true, turn: 1, hasDelta: false }))
      .toBe('NO_CHANGE (previous_response_id)');
    expect(deriveStrategy({ endpoint: 'responses', hasPreviousResponseId: true, turn: 1, hasDelta: true }))
      .toBe('APPEND_DELTA');
    expect(deriveStrategy({ endpoint: 'responses', hasPreviousResponseId: false, turn: 0, hasDelta: false }))
      .toBe('FULL_SEND');
  });

  it('askSubQ stamps chat follow-ups with the warm-prefix strategy', async () => {
    const fetchImpl = vi.fn(async () =>
      new Response(
        JSON.stringify({
          choices: [{ message: { content: 'ok' } }],
          usage: { prompt_tokens: 1000, completion_tokens: 10, prompt_tokens_details: { cached_tokens: 990 } },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      ),
    ) as unknown as typeof fetch;
    const result = await askSubQ(
      { ...baseReq, endpoint: 'chat', turn: 2 },
      { fetchImpl, sleep: async () => {} },
    );
    expect(result.telemetry.strategy).toContain('warm prefix');
    expect(result.telemetry.strategy).not.toBe('FULL_SEND');
  });
});

describe('retry-after, abort, timeout and redaction', () => {
  it('parseRetryAfterMs handles delta-seconds and HTTP-dates', () => {
    expect(parseRetryAfterMs(new Response('', { headers: { 'Retry-After': '3' } }))).toBe(3000);
    expect(parseRetryAfterMs(new Response('', { headers: {} }))).toBeNull();
    const future = new Date(Date.now() + 5000).toUTCString();
    const ms = parseRetryAfterMs(new Response('', { headers: { 'Retry-After': future } }));
    expect(ms).not.toBeNull();
    expect(ms as number).toBeGreaterThan(3000);
    expect(ms as number).toBeLessThanOrEqual(5000);
  });

  it('honours Retry-After over exponential backoff', async () => {
    let calls = 0;
    const delays: number[] = [];
    const fetchImpl = vi.fn(async () => {
      calls += 1;
      if (calls === 1) return new Response('slow down', { status: 429, headers: { 'Retry-After': '2' } });
      return new Response(
        JSON.stringify({
          id: 'resp_1',
          output: [{ content: [{ text: 'done' }] }],
          usage: { input_tokens: 100, output_tokens: 5, input_tokens_details: { cached_tokens: 64 } },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      );
    }) as unknown as typeof fetch;
    const result = await askSubQ(baseReq, {
      fetchImpl,
      sleep: async (ms) => {
        delays.push(ms);
      },
    });
    expect(result.answer).toBe('done');
    expect(delays).toEqual([2000]);
  });

  it('bails immediately when the caller signal is already aborted (fetch never called)', async () => {
    const fetchImpl = vi.fn(async () => new Response('{}', { status: 200 })) as unknown as typeof fetch;
    await expect(
      askSubQ({ ...baseReq, signal: AbortSignal.abort() }, { fetchImpl, sleep: async () => {} }),
    ).rejects.toThrow(/aborted/i);
    expect(fetchImpl).not.toHaveBeenCalled();
  });

  it('times out via the internal AbortController', async () => {
    const fetchImpl = vi.fn(
      (_url: unknown, init?: RequestInit) =>
        new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => reject(new Error('fetch aborted')));
        }),
    ) as unknown as typeof fetch;
    await expect(
      askSubQ(baseReq, { fetchImpl, sleep: async () => {}, timeoutMs: 10 }),
    ).rejects.toThrow(/timed out/i);
  });

  it('redacts sk-… and subq_… secrets from error details before they reach the DOM', async () => {
    expect(redactSecrets('key sk-abcdef123456 and subq_secret9876 leaked')).not.toContain('abcdef123456');
    expect(redactSecrets('key sk-abcdef123456 and subq_secret9876 leaked')).not.toContain('secret9876');
    expect(redactSecrets('key sk-abcdef123456')).toContain('[REDACTED]');
    const fetchImpl = vi.fn(async () =>
      new Response(
        JSON.stringify({ error: { message: 'bad key sk-abcdef1234567890 subq_toplevelsecret1' } }),
        { status: 401 },
      ),
    ) as unknown as typeof fetch;
    const err = await askSubQ(baseReq, { fetchImpl, sleep: async () => {} }).catch(
      (e: unknown) => e as Error,
    );
    expect(err).toBeInstanceOf(Error);
    expect((err as Error).message).not.toContain('abcdef1234567890');
    expect((err as Error).message).not.toContain('toplevelsecret1');
    expect((err as Error).message).toContain('[REDACTED]');
  });
});

describe('demo telemetry (no key)', () => {
  it('turn 1 is cold; an unchanged turn 2 predicts a 64-aligned hit', () => {
    const { files } = parseDemoRepo();
    const t1 = demoTelemetry({ files, question: 'q?', turn: 0, editedPaths: [] });
    expect(t1.cached_tokens).toBe(0);
    const t2 = demoTelemetry({ files, question: 'q?', turn: 1, editedPaths: [] });
    expect(t2.cached_tokens).toBeGreaterThan(0);
    expect(t2.cached_tokens % 64).toBe(0);
    expect(t2.cache_hit_pct).toBeGreaterThan(90);
  });
});
