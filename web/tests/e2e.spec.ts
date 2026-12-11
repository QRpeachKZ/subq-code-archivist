import { expect, test, type Page } from '@playwright/test';

function watchErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on('console', (msg) => {
    if (msg.type() === 'error') errors.push(msg.text());
  });
  page.on('pageerror', (err) => errors.push(err.message));
  return errors;
}

test('app loads with zero console or page errors', async ({ page }) => {
  const errors = watchErrors(page);
  await page.goto('/');
  await expect(page.getByTestId('tab-playground')).toBeVisible();
  await expect(page.getByTestId('file-list')).toBeVisible();
  await expect(page.getByTestId('file-row')).toHaveCount(8);
  expect(errors).toEqual([]);
});

test('switching between all 3 tabs works cleanly', async ({ page }) => {
  const errors = watchErrors(page);
  await page.goto('/');

  await page.getByTestId('tab-simulator').click();
  await expect(page.getByTestId('prefix-viz')).toBeVisible();
  await expect(page.getByTestId('viz-file-block').first()).toBeVisible();

  await page.getByTestId('tab-benchmarks').click();
  await expect(page.getByTestId('bench-root')).toBeVisible();
  await expect(page.getByTestId('bench-accuracy-table')).toBeVisible();
  await expect(page.getByTestId('bench-sample-badge')).toHaveCount(0);

  await page.getByTestId('tab-playground').click();
  await expect(page.getByTestId('demo-load-btn')).toBeVisible();
  expect(errors).toEqual([]);
});

test('built-in demo repo: strips comments, excludes docs, Cold→Hot layout', async ({ page }) => {
  await page.goto('/');
  await page.getByTestId('demo-load-btn').click();

  const rows = page.getByTestId('file-row');
  await expect(rows).toHaveCount(8);
  // .md / lockfile / binary / minified files never become file rows.
  await expect(page.getByTestId('file-list')).not.toContainText('README.md');
  await expect(page.getByTestId('file-list')).not.toContainText('package-lock.json');

  // HEAD is the cold constants file; TAIL is the hot UI file.
  await expect(rows.first()).toContainText('src/config/constants.ts');
  await expect(rows.last()).toContainText('src/ui/FileTree.tsx');

  // Expand the HEAD file: URLs inside strings survive, comments are gone.
  await rows.first().getByTestId('file-toggle').click();
  const preview = page.getByTestId('code-preview').first();
  await expect(preview).toBeVisible();
  await expect(preview).toContainText('https://api.subq.ai/v1//responses');
  await expect(preview).not.toContainText('Block comments like this one');
  await expect(preview).not.toContainText('trailing comment marker');
});

test('simulator: editing HEAD vs TAIL updates metrics and shows the decision', async ({ page }) => {
  await page.goto('/');
  await page.getByTestId('tab-simulator').click();
  await expect(page.getByTestId('prefix-viz')).toBeVisible();

  const blocks = page.getByTestId('viz-file-block');
  await expect(blocks).toHaveCount(8);
  const decision = page.getByTestId('decision-panel');
  await expect(decision).not.toContainText('WINNER');

  // Edit the cold HEAD file (first block).
  await blocks.first().click();
  await expect(decision).toContainText('WINNER');
  await expect(decision).toContainText(/KEEP_ORDER|APPEND_DELTA|REORDER/);
  const afterHead = await decision.innerText();
  await expect(page.getByTestId('policy-bar-dynamic_cache_aware')).toBeVisible();
  await expect(page.getByTestId('sim-chart-hit')).toBeVisible();

  // Edit the hot TAIL file (last block) — the panel must recompute.
  await page.getByTestId('viz-file-block').last().click();
  await expect(decision).toContainText('WINNER');
  const afterTail = await decision.innerText();
  expect(afterTail).not.toEqual(afterHead);
  await expect(page.getByTestId('sim-chart-saved')).toBeVisible();
});

test('simulator presets: hot tail appends a delta, replay runs git history', async ({ page }) => {
  await page.goto('/');
  await page.getByTestId('tab-simulator').click();

  await page.getByTestId('preset-hot').click();
  await expect(page.getByTestId('decision-panel')).toContainText(/KEEP_ORDER|APPEND_DELTA/);

  await page.getByTestId('preset-replay').click();
  await expect(page.getByTestId('decision-panel')).toContainText('WINNER');
  await expect(page.getByTestId('sim-chart-hit')).toBeVisible();
});

test('asking in Demo Mode returns an answer and updates the telemetry HUD', async ({ page }) => {
  await page.goto('/');
  await page.getByTestId('ask-input').fill('Where is the cache optimizer decision made?');
  await page.getByTestId('ask-button').click();

  const answer = page.getByTestId('answer-panel');
  await expect(answer).toBeVisible();
  await expect(answer).toContainText('DEMO MODE');
  await expect(answer).toContainText('src/config/constants.ts');
  await expect(page.getByTestId('telemetry-hud')).toBeVisible();
  await expect(page.getByTestId('telemetry-cached')).toHaveText('0');

  // Second identical turn: the frozen prefix is reused → cached_tokens jumps.
  await page.getByTestId('ask-button').click();
  await expect(page.getByTestId('telemetry-cached')).not.toHaveText('0');
  await expect(page.getByTestId('telemetry-hud')).toContainText(/9\d\.\d%/);
});

test('benchmark lab reads benchmarks.json and the CLI snippet copies', async ({ page }) => {
  await page.goto('/');
  await page.getByTestId('tab-benchmarks').click();
  await expect(page.getByTestId('bench-sample-badge')).toHaveCount(0);
  await expect(page.getByTestId('bench-accuracy-table')).toContainText('psf/black');
  await expect(page.getByTestId('bench-accuracy-table')).toContainText('junegunn/fzf');
  await expect(page.getByTestId('cli-snippet')).toContainText('archivist simulate');
  await page.getByTestId('copy-cli-btn').click();
  await expect(page.getByTestId('copy-cli-btn')).toContainText('Copied');
});

test('mobile viewport 390x844 renders without horizontal overflow', async ({ page }) => {
  const errors = watchErrors(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');
  await expect(page.getByTestId('tab-playground')).toBeVisible();

  const noOverflow = await page.evaluate(() => {
    const doc = document.documentElement;
    return doc.scrollWidth <= window.innerWidth + 1 && document.body.scrollWidth <= window.innerWidth + 1;
  });
  expect(noOverflow).toBe(true);

  await page.getByTestId('tab-simulator').click();
  await expect(page.getByTestId('prefix-viz')).toBeVisible();
  const noOverflowSim = await page.evaluate(
    () => document.documentElement.scrollWidth <= window.innerWidth + 1,
  );
  expect(noOverflowSim).toBe(true);
  expect(errors).toEqual([]);
});
