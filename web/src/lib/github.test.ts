import { describe, expect, it, vi } from 'vitest';
import { fetchGitHubRepo, parseRepoInput } from './github';

const jsonRes = (body: unknown, status = 200, headers: Record<string, string> = {}) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', ...headers },
  });

describe('parseRepoInput', () => {
  it('parses owner/repo, full URLs, .git suffixes and trailing slashes', () => {
    expect(parseRepoInput('psf/requests')).toEqual({ owner: 'psf', repo: 'requests' });
    expect(parseRepoInput('https://github.com/pallets/flask')).toEqual({ owner: 'pallets', repo: 'flask' });
    expect(parseRepoInput('https://github.com/QRpeachKZ/subq-code-archivist.git')).toEqual({
      owner: 'QRpeachKZ',
      repo: 'subq-code-archivist',
    });
    expect(parseRepoInput('  owner/repo/  ')).toEqual({ owner: 'owner', repo: 'repo' });
  });

  it('rejects anything that is not exactly owner/repo', () => {
    expect(() => parseRepoInput('')).toThrow(/owner\/repo/);
    expect(() => parseRepoInput('justrepo')).toThrow(/owner\/repo/);
    expect(() => parseRepoInput('a/b/c')).toThrow(/owner\/repo/);
    expect(() => parseRepoInput('bad owner/repo')).toThrow(/Invalid/);
    expect(() => parseRepoInput('https://github.com/onlyowner')).toThrow(/owner\/repo/);
  });
});

function treeFetch(rawResponder: (url: string) => Response): typeof fetch {
  return vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes('api.github.com')) {
      return jsonRes({ tree: [{ path: 'src/a.ts', type: 'blob' }], truncated: false });
    }
    return rawResponder(url);
  }) as unknown as typeof fetch;
}

describe('fetchGitHubRepo rate-limit surfacing', () => {
  it('tree 403 surfaces the rate-limit message', async () => {
    const fetchImpl = vi.fn(async () =>
      jsonRes({ message: 'API rate limit exceeded' }, 403, {
        'x-ratelimit-reset': String(Math.floor(Date.now() / 1000) + 3600),
      }),
    ) as unknown as typeof fetch;
    await expect(fetchGitHubRepo('psf/requests', { fetchImpl })).rejects.toThrow(/rate limit/i);
  });

  it('tree 429 surfaces the rate-limit message', async () => {
    const fetchImpl = vi.fn(async () => jsonRes({ message: 'too many' }, 429)) as unknown as typeof fetch;
    await expect(fetchGitHubRepo('psf/requests', { fetchImpl })).rejects.toThrow(/rate limit/i);
  });

  it('raw-file 429 is surfaced as a rate-limit error, not silently skipped', async () => {
    const fetchImpl = treeFetch(() =>
      jsonRes({ message: 'rate limited' }, 429, {
        'x-ratelimit-reset': String(Math.floor(Date.now() / 1000) + 600),
      }),
    );
    await expect(fetchGitHubRepo('psf/requests', { fetchImpl })).rejects.toThrow(/rate limit/i);
  });

  it('raw-file 403 is surfaced as a rate-limit error', async () => {
    const fetchImpl = treeFetch(() => new Response('forbidden', { status: 403 }));
    await expect(fetchGitHubRepo('psf/requests', { fetchImpl })).rejects.toThrow(/rate limit/i);
  });

  it('raw-file 404 still skips that file without throwing', async () => {
    const fetchImpl = treeFetch(() => new Response('not found', { status: 404 }));
    const result = await fetchGitHubRepo('psf/requests', { fetchImpl });
    expect(result.files).toHaveLength(0);
    expect(result.skippedCount).toBe(1);
  });

  it('happy path parses fetched code files', async () => {
    const fetchImpl = treeFetch(() => new Response('// gone\nconst a = 1; // gone too\n', { status: 200 }));
    const result = await fetchGitHubRepo('psf/requests', { fetchImpl });
    expect(result.fetchedCount).toBe(1);
    expect(result.files).toHaveLength(1);
    expect(result.files[0]?.path).toBe('src/a.ts');
    expect(result.files[0]?.strippedContent).toContain('const a = 1;');
    expect(result.files[0]?.strippedContent).not.toContain('gone');
  });
});
