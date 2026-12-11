import { describe, expect, it } from 'vitest';
import {
  defaultVolatility,
  estimateTokens,
  isCodeFile,
  parseRawEntries,
  promptTokensForFile,
} from './files';
import { parseDemoRepo } from './demoRepo';
import { buildContextText } from './subq';

describe('code-only filter', () => {
  it('includes source files across languages', () => {
    for (const p of ['src/a.ts', 'src/b.tsx', 'core/mod.py', 'main.go', 'lib.rs', 'App.java', 'x.cpp', 'q.sql']) {
      expect(isCodeFile(p), p).toBe(true);
    }
  });

  it('excludes docs, lockfiles, binaries and build/vendor trees', () => {
    for (const p of [
      'README.md',
      'docs/guide.txt',
      'package-lock.json',
      'yarn.lock',
      'Cargo.lock',
      'assets/logo.png',
      'node_modules/pkg/index.js',
      'dist/bundle.js',
      'target/debug/build.rs',
      'vendor/lib.go',
      '.venv/lib/python3.11/site.py',
      'src/legacy.min.js',
      '.github/workflows/ci.ts',
      'data.bin',
    ]) {
      expect(isCodeFile(p), p).toBe(false);
    }
  });

  it('heuristic volatility ranks tests hotter than config', () => {
    expect(defaultVolatility('tests/test_api.py')).toBeGreaterThan(defaultVolatility('src/config/settings.ts'));
  });
});

describe('parseRawEntries + built-in demo', () => {
  it('strips comments, counts savings and reports exclusions', () => {
    const parsed = parseRawEntries([
      {
        path: 'a.ts',
        content:
          '// gone one\n// gone two, a longer comment line here\nconst url = "https://x.dev//y"; // gone too\nconst n = 1;\n',
      },
      { path: 'README.md', content: '# docs' },
      { path: 'b.py', content: '# gone\nx = "# keep"\n' },
    ]);
    expect(parsed.files.map((f) => f.path)).toEqual(expect.arrayContaining(['a.ts', 'b.py']));
    expect(parsed.excludedCount).toBe(1);
    const a = parsed.files.find((f) => f.path === 'a.ts');
    expect(a?.strippedContent).toContain('https://x.dev//y');
    expect(a?.strippedTokens).toBeLessThan(a?.rawTokens ?? 0);
    // strippedTokens counts the prompt block (header + separator), not bare code.
    expect(a?.strippedTokens).toBe(promptTokensForFile('a.ts', a?.strippedContent ?? ''));
    expect(a?.strippedTokens).toBeGreaterThan(estimateTokens(a?.strippedContent ?? ''));

    // Sum of per-file prompt tokens agrees with the assembled context text
    // (within per-file rounding): header/separator tokens are accounted for.
    const sumTokens = parsed.files.reduce((s, f) => s + f.strippedTokens, 0);
    const contextTokens = estimateTokens(buildContextText(parsed.files));
    expect(sumTokens).toBeGreaterThanOrEqual(contextTokens);
    expect(sumTokens - contextTokens).toBeLessThanOrEqual(parsed.files.length + 1);
  });

  it('demo repo: 8 code files, docs/lockfile/binary/minified excluded, Cold→Hot order', () => {
    const demo = parseDemoRepo();
    expect(demo.files).toHaveLength(8);
    expect(demo.excludedCount).toBe(4);
    expect(demo.excludedPaths).toContain('README.md');
    const paths = demo.files.map((f) => f.path);
    expect(paths[0]).toBe('src/config/constants.ts'); // coldest at HEAD
    expect(paths[paths.length - 1]).toBe('src/ui/FileTree.tsx'); // hottest at TAIL
    const vols = demo.files.map((f) => f.volatility);
    expect([...vols].sort((x, y) => x - y)).toEqual(vols);
    // String-literal traps survive stripping in the demo corpus.
    const constants = demo.files.find((f) => f.path === 'src/config/constants.ts');
    expect(constants?.strippedContent).toContain('https://api.subq.ai/v1//responses');
    const py = demo.files.find((f) => f.path === 'src/parsers/comments.py');
    expect(py?.strippedContent).toContain('# not a comment inside this string');
    expect(py?.strippedContent).not.toContain('trailing comment: strip');
  });
});
