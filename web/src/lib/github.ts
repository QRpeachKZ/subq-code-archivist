import { isCodeFile, parseRawEntries } from './files';
import type { CodeFile } from './types';

// Browser GitHub loader: tree via the REST API, raw files from
// raw.githubusercontent.com, concurrency-capped (default 6) so we stay
// polite to unauthenticated rate limits (60 req/hour/IP).

export interface GitHubRepo {
  owner: string;
  repo: string;
}

export interface GitHubLoadResult {
  repo: GitHubRepo;
  files: CodeFile[];
  excludedCount: number;
  fetchedCount: number;
  skippedCount: number;
  truncated: boolean;
  treeTruncated: boolean;
}

export function parseRepoInput(input: string): GitHubRepo {
  const cleaned = input
    .trim()
    .replace(/^https?:\/\/(www\.)?github\.com\//i, '')
    .replace(/\.git$/, '')
    .replace(/\/+$/, '');
  const parts = cleaned.split('/').filter(Boolean);
  if (parts.length !== 2) {
    throw new Error(`Expected "owner/repo" (or a github.com URL), got "${input}".`);
  }
  const [owner, repo] = parts as [string, string];
  if (!/^[\w.-]+$/.test(owner) || !/^[\w.-]+$/.test(repo)) {
    throw new Error(`Invalid repository name "${input}". Use owner/repo, e.g. psf/requests.`);
  }
  return { owner, repo };
}

async function mapWithConcurrency<T, R>(
  items: T[],
  limit: number,
  fn: (item: T) => Promise<R>,
): Promise<R[]> {
  const results: R[] = new Array(items.length);
  let next = 0;
  const workers = Array.from({ length: Math.max(1, Math.min(limit, items.length)) }, async () => {
    while (next < items.length) {
      const idx = next;
      next += 1;
      results[idx] = await fn(items[idx] as T);
    }
  });
  await Promise.all(workers);
  return results;
}

function rateLimitMessage(res: Response): string {
  const reset = res.headers.get('x-ratelimit-reset');
  const when = reset ? new Date(Number(reset) * 1000).toLocaleTimeString() : 'later';
  return `GitHub API rate limit reached (unauthenticated: 60 requests/hour). The reset time is ${when}. Wait, or load the built-in demo / local files instead.`;
}

export interface FetchGitHubOptions {
  maxFiles?: number;
  concurrency?: number;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
  onProgress?: (done: number, total: number) => void;
}

export async function fetchGitHubRepo(
  input: string,
  options: FetchGitHubOptions = {},
): Promise<GitHubLoadResult> {
  const { owner, repo } = parseRepoInput(input);
  const fetchImpl = options.fetchImpl ?? fetch;
  const maxFiles = options.maxFiles ?? 40;
  const concurrency = options.concurrency ?? 6;
  const enc = (s: string) => s.split('/').map(encodeURIComponent).join('/');

  const treeRes = await fetchImpl(
    `https://api.github.com/repos/${owner}/${repo}/git/trees/HEAD?recursive=1`,
    { signal: options.signal, headers: { Accept: 'application/vnd.github+json' } },
  );
  if (treeRes.status === 404) {
    throw new Error(`Repository ${owner}/${repo} not found (or it is private). Only public repos can be loaded without a token.`);
  }
  if (treeRes.status === 403 || treeRes.status === 429) {
    throw new Error(rateLimitMessage(treeRes));
  }
  if (!treeRes.ok) {
    throw new Error(`GitHub tree request failed with HTTP ${treeRes.status}.`);
  }
  const tree = (await treeRes.json()) as {
    tree?: { path: string; type: string }[];
    truncated?: boolean;
  };
  const allEntries = tree.tree ?? [];
  const codePaths = allEntries
    .filter((e) => e.type === 'blob' && isCodeFile(e.path))
    .map((e) => e.path)
    .sort();
  const selected = codePaths.slice(0, maxFiles);
  const truncated = codePaths.length > maxFiles;

  let done = 0;
  // A 403/429 on any raw fetch means we are rate-limited: surface it loudly
  // instead of silently folding every remaining file into skippedCount.
  let rateLimitError: Error | null = null;
  const fetched = await mapWithConcurrency(selected, concurrency, async (path) => {
    if (rateLimitError) return null;
    try {
      const res = await fetchImpl(
        `https://raw.githubusercontent.com/${owner}/${repo}/HEAD/${enc(path)}`,
        { signal: options.signal },
      );
      if (res.status === 403 || res.status === 429) {
        rateLimitError = new Error(rateLimitMessage(res));
        return null;
      }
      if (!res.ok) return null;
      const content = await res.text();
      return { path, content };
    } finally {
      done += 1;
      options.onProgress?.(done, selected.length);
    }
  });
  if (rateLimitError) throw rateLimitError;

  const ok = fetched.filter((f): f is NonNullable<typeof f> => f !== null);
  // Excluded count covers every non-code tree entry we filtered out.
  const excludedCount = allEntries.filter((e) => e.type === 'blob').length - codePaths.length;
  const parsed = parseRawEntries(ok);

  return {
    repo: { owner, repo },
    files: parsed.files,
    excludedCount,
    fetchedCount: ok.length,
    skippedCount: selected.length - ok.length,
    truncated,
    treeTruncated: Boolean(tree.truncated),
  };
}
