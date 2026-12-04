/**
 * End-to-end verification of Lesson 7.1 (LSTM) in both English and Hebrew:
 * language & direction, zero horizontal overflow, live figure canvas inks, step walk drives the
 * Latch & Constant Error Carousel figure without errors, live timescale readout matches the math
 * core, a check question grades and writes progress to localStorage, Lab & Video embeds are
 * present, and the English/Hebrew pages match part for part.
 */

import { expect, test, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, overflow, progress, walkSteps } from './helpers';

const errorsOf = (page: Page) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  return errors;
};

for (const lang of ['en', 'he'] as const) {
  test(`lesson 7.1 renders in ${lang}, inks fig-7-1a, walks steps, and records progress`, async ({ page }) => {
    const errors = errorsOf(page);
    await page.goto(`/${lang}/lessons/7-1/`);
    await expect(page.locator('html')).toHaveAttribute('lang', lang);
    await expect(page.locator('html')).toHaveAttribute('dir', lang === 'he' ? 'rtl' : 'ltr');
    expect(await overflow(page)).toBe(0);

    // Live figure hydrates and inks pixels onto its canvas
    const fig = page.locator('#fig-7-1a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas'));
    await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(200);

    // Walk every scrollytelling step without errors
    const count = await walkSteps(page);
    expect(count).toBe(8);

    // Freeze steps so scrolling doesn't reset the Latch figure during readout check
    await freezeSteps(page);
    await fig.scrollIntoViewIfNeeded();
    await fig.locator('button.tool[aria-label]').first().click(); // reset to lag=50, bf=3.0, mode='full'
    // Characteristic timescale: 1 + e^3 = 21.0855... -> "21.1"
    await expect(fig.locator('[data-testid="lstm-tau"]')).toContainText('21.1');
    await expect(fig.locator('[data-testid="lstm-updates"]')).toContainText('0');

    // Grade a check question and verify progress persistence
    const card = page.locator('[data-qid="Q-7.1-cell-vs-h"]');
    await card.scrollIntoViewIfNeeded();
    await hydrated(card);
    await card.locator('.q-choice').first().click();
    await card.locator('.q-actions .btn.primary').first().click();
    await expect(card.locator('.q-feedback')).toBeVisible();
    const p = await progress(page);
    expect(p?.attempts?.length).toBeGreaterThanOrEqual(1);

    // Video and Lab card are present
    await expect(page.locator('[data-video="media/07-lstm.mp4"] video source')).toHaveAttribute('src', '/media/07-lstm.mp4');
    await expect(page.locator('[data-lab="07-lstm"] a')).toHaveCount(4);

    expect(errors).toEqual([]);
  });
}

test('English and Hebrew lesson 7.1 share the exact same structural shape', async ({ page }) => {
  const shape = async (lang: 'en' | 'he') => {
    await page.goto(`/${lang}/lessons/7-1/`);
    return page.evaluate(() => ({
      spreads: document.querySelectorAll('.spread').length,
      figures: Array.from(document.querySelectorAll<HTMLElement>('figure.fig')).map((f) => f.id),
      steps: document.querySelectorAll('[data-step]').length,
      formulas: document.querySelectorAll('.formula-card').length,
      examples: document.querySelectorAll('section.block-example, [data-block="example"]').length,
      checks: document.querySelectorAll('[data-qid]').length,
      objectives: document.querySelectorAll('[data-objective]').length,
    }));
  };
  expect(await shape('he')).toEqual(await shape('en'));
});
