/**
 * End-to-end verification of Lesson 11.1 (Pointer Networks) in both English and Hebrew:
 * language & direction, zero horizontal overflow, live convex hull / TSP canvas inks, step walk
 * drives PointerHull without errors, live output vocab n readout matches the math core, a check
 * question grades and writes progress to localStorage, and EN/HE pages match part for part.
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
  test(`lesson 11.1 renders in ${lang}, inks fig-11-1a, walks steps, and records progress`, async ({ page }) => {
    const errors = errorsOf(page);
    await page.goto(`/${lang}/lessons/11-1/`);
    await expect(page.locator('html')).toHaveAttribute('lang', lang);
    await expect(page.locator('html')).toHaveAttribute('dir', lang === 'he' ? 'rtl' : 'ltr');
    expect(await overflow(page)).toBe(0);

    // Live figure hydrates and inks pixels onto its canvas
    const fig = page.locator('#fig-11-1a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas'));
    await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(200);

    // Walk every scrollytelling step without errors
    const count = await walkSteps(page);
    expect(count).toBe(6);

    // Freeze steps so scrolling doesn't reset the figure during readout check
    await freezeSteps(page);
    await fig.scrollIntoViewIfNeeded();
    await fig.locator('button.tool[aria-label]').first().click(); // reset to hull, n=10, step=2
    await expect(fig.locator('[data-testid="ptr-n"]')).toContainText('10');
    await expect(fig.locator('[data-testid="ptr-target"]')).toContainText(/^P\d+$/);

    // Grade a check question and verify progress persistence
    const card = page.locator('[data-qid="Q-11.1-fixed-vocab-fail"]');
    await card.scrollIntoViewIfNeeded();
    await hydrated(card);
    await card.locator('.q-choice').first().click();
    await card.locator('.q-actions .btn.primary').first().click();
    await expect(card.locator('.q-feedback')).toBeVisible();
    const p = await progress(page);
    expect(p?.attempts?.length).toBeGreaterThanOrEqual(1);

    expect(errors).toEqual([]);
  });
}

test('English and Hebrew lesson 11.1 share the exact same structural shape', async ({ page }) => {
  const shape = async (lang: 'en' | 'he') => {
    await page.goto(`/${lang}/lessons/11-1/`);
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
