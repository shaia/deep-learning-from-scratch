/**
 * End-to-end verification of Lesson 10.1 (Attention) in both English and Hebrew:
 * language & direction, zero horizontal overflow, live alignment heatmap canvas inks, step walk
 * drives AttentionMatrix without errors, live sum/peak readouts match the math core, a check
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
  test(`lesson 10.1 renders in ${lang}, inks fig-10-1a, walks steps, and records progress`, async ({ page }) => {
    const errors = errorsOf(page);
    await page.goto(`/${lang}/lessons/10-1/`);
    await expect(page.locator('html')).toHaveAttribute('lang', lang);
    await expect(page.locator('html')).toHaveAttribute('dir', lang === 'he' ? 'rtl' : 'ltr');
    expect(await overflow(page)).toBe(0);

    // Live figure hydrates and inks pixels onto its canvas
    const fig = page.locator('#fig-10-1a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas'));
    await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(200);

    // Walk every scrollytelling step without errors
    const count = await walkSteps(page);
    expect(count).toBe(6);

    // Freeze steps so scrolling doesn't reset the figure during readout check
    await freezeSteps(page);
    await fig.scrollIntoViewIfNeeded();
    await fig.locator('button.tool[aria-label]').first().click(); // reset to reorder, step=4 ("zone"), temp=1.0
    await expect(fig.locator('[data-testid="att-sum"]')).toContainText('1.00');
    await expect(fig.locator('[data-testid="att-peak"]')).toContainText('Area');

    // Grade a check question and verify progress persistence
    const card = page.locator('[data-qid="Q-10.1-break-bottleneck"]');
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

test('English and Hebrew lesson 10.1 share the exact same structural shape', async ({ page }) => {
  const shape = async (lang: 'en' | 'he') => {
    await page.goto(`/${lang}/lessons/10-1/`);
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
