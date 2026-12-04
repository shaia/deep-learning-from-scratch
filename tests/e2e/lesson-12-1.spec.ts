/**
 * End-to-end verification of Lesson 12.1 (Order Matters: Seq2Seq for Sets) in both English and
 * Hebrew: language & direction, zero horizontal overflow, live SetProcessBlock canvas inks, step
 * walk runs without errors, live drift readout confirms 0.0000 permutation invariance for Set2Set,
 * a check question grades and persists progress, and EN/HE pages match part for part.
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
  test(`lesson 12.1 renders in ${lang}, inks fig-12-1a, walks steps, and records progress`, async ({ page }) => {
    const errors = errorsOf(page);
    await page.goto(`/${lang}/lessons/12-1/`);
    await expect(page.locator('html')).toHaveAttribute('lang', lang);
    await expect(page.locator('html')).toHaveAttribute('dir', lang === 'he' ? 'rtl' : 'ltr');
    expect(await overflow(page)).toBe(0);

    // Live figure hydrates and inks pixels onto its canvas
    const fig = page.locator('#fig-12-1a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas'));
    await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(200);

    // Walk every scrollytelling step without errors
    const count = await walkSteps(page);
    expect(count).toBe(5);

    // Freeze steps so scrolling doesn't reset the figure during readout check
    await freezeSteps(page);
    await fig.scrollIntoViewIfNeeded();
    await fig.locator('button.tool[aria-label]').first().click(); // reset to set2set, shuffled=true, P=3
    await expect(fig.locator('[data-testid="set-drift"]')).toContainText('0.0000');
    await expect(fig.locator('[data-testid="set-steps"]')).toContainText('3');

    // Grade a check question and verify progress persistence
    const card = page.locator('[data-qid="Q-12.1-rnn-not-inv"]');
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

test('English and Hebrew lesson 12.1 share the exact same structural shape', async ({ page }) => {
  const shape = async (lang: 'en' | 'he') => {
    await page.goto(`/${lang}/lessons/12-1/`);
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
