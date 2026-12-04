import { defineConfig, devices } from '@playwright/test';

// Local runs and CI both use Playwright's own Chromium.
// After upgrading @playwright/test, run `npx playwright install chromium` once.
// One preview server per checkout: parallel worktrees each set their own E2E_PORT.
const port = Number(process.env.E2E_PORT ?? 4371);

export default defineConfig({
  testDir: 'tests/e2e',
  timeout: 30_000,
  globalTimeout: 25 * 60_000,
  fullyParallel: true,
  reporter: process.env.CI ? 'github' : 'list',
  use: {
    baseURL: `http://localhost:${port}`,
    trace: 'retain-on-failure',
  },
  projects: [
    { name: 'desktop', use: { ...devices['Desktop Chrome'], viewport: { width: 1366, height: 900 } } },
    { name: 'mobile', use: { ...devices['Pixel 7'] } },
  ],
  webServer: {
    command: `npx astro preview --port ${port}`,
    url: `http://localhost:${port}`,
    reuseExistingServer: !process.env.CI,
    timeout: 60_000,
  },
});
