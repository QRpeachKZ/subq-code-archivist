import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

// base: './' is REQUIRED so the built site works from the GitHub Pages
// subpath https://qrpeachkz.github.io/subq-code-archivist/ as well as
// from a local preview server / file hosting root.
export default defineConfig({
  plugins: [react()],
  base: './',
  server: {
    port: 5173,
    host: '127.0.0.1',
  },
  preview: {
    port: 4173,
    host: '127.0.0.1',
  },
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts', 'src/**/*.test.tsx'],
  },
});
