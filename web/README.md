# subq-code-archivist — web console

Static **Vite + React 19 + TypeScript** app (zero backend) deployed to GitHub
Pages from the production build. `vite.config.ts` sets `base: './'`, so the
bundle works from the subpath `https://qrpeachkz.github.io/subq-code-archivist/`.

## Views

1. **Live Playground** — load a public GitHub repo (GitHub REST tree + raw files,
   concurrency-capped at 6), local files/folder (picker or drag-and-drop), or the
   built-in offline demo. A string-safe lexer strips comments (never inside
   string/template/regex literals), docs/lockfiles/binaries are excluded, files
   are frozen Cold→Hot, and questions go to SubQ Savant 1.4 with a BYOK key kept
   only in `localStorage` (`subq_archivist_api_key`). Without a key, Demo Mode
   simulates answers + telemetry with the real 64-token prefix math.
2. **Cache-Hit Simulator** — clickable 64-token KV prefix visualizer (HEAD cold →
   TAIL hot), presets (edit hot tail / edit cold head / shift churn / replay git
   history), all 4 policies side by side, the KEEP_ORDER vs APPEND_DELTA vs
   REORDER cost-benefit panel, and pure-SVG cumulative hit-% / savings charts.
3. **Benchmark Lab** — reads `./benchmarks.json` at runtime (schema in
   `src/lib/types.ts`; flagged `"is_sample": true` until the real benchmark
   runner overwrites it): hypothesis verdict, RepoQA/CodeRAG accuracy table,
   comment-stripping token savings, Savant 1.4 multi-turn `cached_tokens`
   telemetry, git-history policy comparison, and a copyable CLI quick-start.

## Develop & verify

```bash
npm install
npm run dev        # http://127.0.0.1:5173
npm run test       # Vitest unit tests (comment stripper, 64-token math, optimizer, SubQ client)
npm run build      # typecheck + production build into dist/
npm run preview    # serve dist/ on http://127.0.0.1:4173
npm run test:e2e   # Playwright against the production preview build
```

For Playwright you need the Chromium build + system libraries:
`npx playwright install chromium` (plus OS deps via `npx playwright install-deps`
on Debian/Ubuntu, or an equivalent locally-extracted `LD_LIBRARY_PATH`).

## Deploy (GitHub Pages)

Build and publish `dist/` — e.g. with the `gh-pages` branch or a Pages action
running `npm ci && npm run build` in `web/`. No environment variables or secrets
are required; the SubQ key is entered by each visitor in the Playground panel.
