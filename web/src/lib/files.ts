import { stripComments } from './stripComments';
import type { CodeFile, RawEntry } from './types';

// ---- code-only filter (SPEC §3.1) ----

export const CODE_EXTENSIONS = new Set([
  'py', 'js', 'jsx', 'ts', 'tsx', 'mjs', 'cjs',
  'go', 'rs', 'java', 'c', 'h', 'cpp', 'cc', 'cxx', 'hpp', 'hh',
  'cs', 'rb', 'php', 'kt', 'kts', 'swift', 'scala', 'lua', 'pl', 'pm',
  'sh', 'bash', 'zsh', 'sql', 'r', 'jl', 'ex', 'exs', 'erl', 'hs', 'clj',
  'dart', 'vue', 'svelte',
]);

const EXCLUDED_DIRS = new Set([
  'node_modules', '.git', '.archivist', 'dist', 'build', 'target', 'vendor',
  '.venv', 'venv', '__pycache__', '.next', 'coverage', 'out', '.idea', '.vscode',
]);

const LOCKFILES = new Set([
  'package-lock.json', 'yarn.lock', 'pnpm-lock.yaml', 'uv.lock', 'Cargo.lock',
  'poetry.lock', 'Gemfile.lock', 'composer.lock', 'Pipfile.lock', 'go.sum',
]);

export function extensionOf(path: string): string {
  const base = path.split('/').pop() ?? path;
  const idx = base.lastIndexOf('.');
  return idx <= 0 ? '' : base.slice(idx + 1).toLowerCase();
}

export function isExcludedPath(path: string): boolean {
  const normalized = path.replace(/\\/g, '/');
  const segments = normalized.split('/').filter(Boolean);
  const base = segments[segments.length - 1] ?? '';
  if (LOCKFILES.has(base)) return true;
  if (segments.some((s) => EXCLUDED_DIRS.has(s))) return true;
  if (segments.some((s) => s.startsWith('.') && s.length > 1 && s !== '.')) {
    // hidden files/dirs (.env, .github/, …) are not source code
    return true;
  }
  if (/\.min\.(js|css|mjs)$/i.test(base)) return true;
  if (/\.map$/i.test(base)) return true;
  return false;
}

export function isCodeFile(path: string): boolean {
  if (isExcludedPath(path)) return false;
  return CODE_EXTENSIONS.has(extensionOf(path));
}

const LANGUAGE_LABELS: Record<string, string> = {
  py: 'Python', js: 'JavaScript', jsx: 'JSX', ts: 'TypeScript', tsx: 'TSX',
  mjs: 'JavaScript', cjs: 'JavaScript', go: 'Go', rs: 'Rust', java: 'Java',
  c: 'C', h: 'C/C++ Header', cpp: 'C++', cc: 'C++', cxx: 'C++', hpp: 'C++ Header', hh: 'C++ Header',
  cs: 'C#', rb: 'Ruby', php: 'PHP', kt: 'Kotlin', kts: 'Kotlin', swift: 'Swift',
  scala: 'Scala', lua: 'Lua', pl: 'Perl', pm: 'Perl', sh: 'Bash', bash: 'Bash',
  zsh: 'Zsh', sql: 'SQL', r: 'R', jl: 'Julia', ex: 'Elixir', exs: 'Elixir',
  erl: 'Erlang', hs: 'Haskell', clj: 'Clojure', dart: 'Dart', vue: 'Vue', svelte: 'Svelte',
};

export function languageOf(path: string): string {
  return LANGUAGE_LABELS[extensionOf(path)] ?? 'Code';
}

// ---- token estimate (browser approximation; server uses tiktoken) ----

/** Rough BPE-like estimate: ~4 chars/token for source code. */
export function estimateTokens(text: string): number {
  if (!text.trim()) return 0;
  return Math.max(1, Math.ceil(text.length / 4));
}

/**
 * The exact per-file block the Playground prompt is built from
 * (see buildContextText in subq.ts): header line + stripped code +
 * separator. Counting strippedTokens over this block — not the bare
 * stripped content — keeps file tokens, context tokens and the
 * 64-token block math in agreement.
 */
export function promptBlockForFile(path: string, strippedContent: string): string {
  return `// ===== ${path} =====\n${strippedContent}\n\n`;
}

export function promptTokensForFile(path: string, strippedContent: string): number {
  return estimateTokens(promptBlockForFile(path, strippedContent));
}

/** Deterministic FNV-1a hash, displayed like a short code_sha256. */
export function simpleHash(text: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x1000193;
  for (let i = 0; i < text.length; i += 1) {
    const c = text.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (c + i), 0x811c9dc5) >>> 0;
  }
  return (h1.toString(16).padStart(8, '0') + h2.toString(16).padStart(8, '0')).slice(0, 16);
}

/** Cheap heuristic volatility for files without git history (0 cold – 1 hot). */
export function defaultVolatility(path: string): number {
  const p = path.toLowerCase();
  let v = 0.32;
  if (/(^|\/)(test|tests|spec|__tests__)/.test(p) || /\.(test|spec)\./.test(p)) v += 0.34;
  if (/(component|view|screen|page|ui|tsx|jsx|vue|svelte)/.test(p)) v += 0.2;
  if (/(config|types|constants|schema|proto|generated)/.test(p)) v -= 0.18;
  if (/(auth|core|kernel|parser|tokenizer|optimizer)/.test(p)) v -= 0.08;
  if (/(main|cli|app|server|index)\.[a-z]+$/.test(p)) v += 0.1;
  return Math.min(0.95, Math.max(0.05, v));
}

export function extractSymbols(stripped: string, _language: string): string[] {
  const found: string[] = [];
  const patterns = [
    /\bfunction\s+([A-Za-z_$][\w$]*)/g,
    /\bclass\s+([A-Za-z_][\w]*)/g,
    /\binterface\s+([A-Za-z_][\w]*)/g,
    /\bdef\s+([A-Za-z_][\w]*)/g,
    /\bfn\s+([A-Za-z_][\w]*)/g,
    /\bfunc\s+([A-Za-z_][\w]*)/g,
    /\bstruct\s+([A-Za-z_][\w]*)/g,
    /\btype\s+([A-Za-z_][\w]*)\s+(?:struct|interface)/g,
    /\bconst\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?\(/g,
    /\bpub\s+(?:async\s+)?fn\s+([A-Za-z_][\w]*)/g,
  ];
  for (const re of patterns) {
    let m: RegExpExecArray | null;
    while ((m = re.exec(stripped)) !== null) {
      if (m[1] && !found.includes(m[1])) found.push(m[1]);
      if (found.length >= 10) return found;
    }
  }
  return found;
}

export interface ParseResult {
  files: CodeFile[];
  excludedCount: number;
  excludedPaths: string[];
}

/** Filter raw entries to code-only files, strip comments, count tokens. */
export function parseRawEntries(entries: RawEntry[]): ParseResult {
  const files: CodeFile[] = [];
  const excludedPaths: string[] = [];
  for (const entry of entries) {
    const path = entry.path.replace(/^\.\//, '');
    if (!isCodeFile(path)) {
      excludedPaths.push(path);
      continue;
    }
    const strippedContent = stripComments(entry.content, path);
    const language = languageOf(path);
    files.push({
      path,
      language,
      rawContent: entry.content,
      strippedContent,
      rawTokens: estimateTokens(entry.content),
      // Prompt-side tokens: stripped code PLUS its header/separator block,
      // matching buildContextText exactly.
      strippedTokens: promptTokensForFile(path, strippedContent),
      volatility: entry.volatility ?? defaultVolatility(path),
      hash: simpleHash(strippedContent),
      symbols: extractSymbols(strippedContent, language),
    });
  }
  files.sort((a, b) => a.volatility - b.volatility || a.path.localeCompare(b.path));
  return { files, excludedCount: excludedPaths.length, excludedPaths };
}

/** Cold → Hot ordering (ascending volatility, then path). */
export function coldToHot(files: CodeFile[]): CodeFile[] {
  return [...files].sort((a, b) => a.volatility - b.volatility || a.path.localeCompare(b.path));
}
