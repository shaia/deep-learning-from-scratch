/**
 * End-to-end verification of Lesson 1.1 (MLP + Backpropagation) in both English and Hebrew:
 * language & direction, zero horizontal overflow, live MLP figure canvas inks, step walk drives
 * the figure without errors, live BCE loss & accuracy readouts update after training, a check
 * question grades and writes progress to localStorage, and EN/HE pages share exact structural parity.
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
  test(`lesson 1.1 renders in ${lang}, inks MLP figure, walks steps, and records progress`, async ({ page }) => {
    const errors = errorsOf(page);
    await page.goto(`/${lang}/lessons/1-1/`);
    await expect(page.locator('html')).toHaveAttribute('lang', lang);
    await expect(page.locator('html')).toHaveAttribute('dir', lang === 'he' ? 'rtl' : 'ltr');
    expect(await overflow(page)).toBe(0);

    // Live MLP figure hydrates and inks pixels onto its canvas
    const fig = page.locator('#fig-1-1a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas'));
    await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(200);

    // Walk every scrollytelling step without errors
    const count = await walkSteps(page);
    expect(count).toBe(6);

    // Freeze steps, reset figure to epoch 0, then click +50 epochs and verify readouts update
    await freezeSteps(page);
    await fig.scrollIntoViewIfNeeded();
    await fig.locator('button.tool[aria-label]').first().click();
    await expect(fig.locator('[data-testid="mlp-epoch"]')).toHaveText('0');
    const lossBefore = parseFloat((await fig.locator('[data-testid="mlp-loss"]').textContent()) ?? '1');
    // Click "+50 epochs" / "+50 אפוקים" (third button in the action row)
    await fig.locator('.sim-controls button.btn').nth(2).click();
    await expect(fig.locator('[data-testid="mlp-epoch"]')).toHaveText('50');
    await expect(fig.locator('[data-testid="mlp-acc"]')).toContainText('%');
    const lossAfter = parseFloat((await fig.locator('[data-testid="mlp-loss"]').textContent()) ?? '1');
    expect(lossAfter).toBeLessThanOrEqual(lossBefore);

    // Grade a check question and verify progress persistence
    const card = page.locator('[data-qid="Q-1.1-step-zero-grad"]');
    await card.scrollIntoViewIfNeeded();
    await hydrated(card);
    await card.locator('.q-choice').first().click();
    await card.locator('.q-actions .btn.primary').first().click();
    await expect(card.locator('.q-feedback')).toBeVisible();
    const p = await progress(page);
    expect(p?.attempts?.length).toBeGreaterThanOrEqual(1);

    // Video and Lab card are present
    await expect(page.locator('[data-video="media/01-mlp-backprop.mp4"] video source')).toHaveAttribute(
      'src',
      '/media/01-mlp-backprop.mp4',
    );
    await expect(page.locator('[data-lab="01-mlp-backprop"] a')).toHaveCount(4);

    expect(errors).toEqual([]);
  });
}

test('English and Hebrew lesson 1.1 share the exact same structural shape', async ({ page }) => {
  const shape = async (lang: 'en' | 'he') => {
    await page.goto(`/${lang}/lessons/1-1/`);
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
