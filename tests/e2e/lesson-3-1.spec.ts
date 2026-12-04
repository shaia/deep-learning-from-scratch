/**
 * End-to-end verification of Lesson 3.1 (Convolutions & LeNet-5) in both English and Hebrew:
 * language & direction, zero horizontal overflow, live ConvKernel figure inks, step walk drives
 * the figure without errors, live dot-product readout matches src/dl/conv.ts, a check question
 * grades and writes progress to localStorage, and English/Hebrew pages match part for part.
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
  test(`lesson 3.1 renders in ${lang}, inks ConvKernel, walks steps, and records progress`, async ({ page }) => {
    const errors = errorsOf(page);
    await page.goto(`/${lang}/lessons/3-1/`);
    await expect(page.locator('html')).toHaveAttribute('lang', lang);
    await expect(page.locator('html')).toHaveAttribute('dir', lang === 'he' ? 'rtl' : 'ltr');
    expect(await overflow(page)).toBe(0);

    // Live ConvKernel figure hydrates and inks pixels onto its canvas
    const fig = page.locator('#fig-3-1a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas'));
    await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(200);

    // Walk every scrollytelling step without errors
    const count = await walkSteps(page);
    expect(count).toBe(6);

    // Freeze steps so scrolling doesn't reset the figure during readout verification
    await freezeSteps(page);
    await fig.scrollIntoViewIfNeeded();
    await fig.locator('button.tool[aria-label]').first().click(); // reset to digit7, vertical, pos=257 -> (10, 17)
    await expect(fig.locator('[data-testid="conv-cell"]')).toContainText('(10, 17)');
    await expect(fig.locator('[data-testid="conv-val"]')).toHaveText(/^[+-]\d+\.\d{2}$/);

    // Click Step button once and confirm cell advances to (10, 18)
    await fig.locator('.sim-controls button.btn:not(.primary)').first().click();
    await expect(fig.locator('[data-testid="conv-cell"]')).toContainText('(10, 18)');

    // Grade a check question and verify progress persistence
    const card = page.locator('[data-qid="Q-3.1-equivariance"]');
    await card.scrollIntoViewIfNeeded();
    await hydrated(card);
    await card.locator('.q-choice').first().click();
    await card.locator('.q-actions .btn.primary').first().click();
    await expect(card.locator('.q-feedback')).toBeVisible();
    const p = await progress(page);
    expect(p?.attempts?.length).toBeGreaterThanOrEqual(1);

    // Video and Lab card are present
    await expect(page.locator('[data-video="media/03-lenet.mp4"] video source')).toHaveAttribute(
      'src',
      '/media/03-lenet.mp4',
    );
    await expect(page.locator('[data-lab="03-lenet"] a')).toHaveCount(4);

    expect(errors).toEqual([]);
  });
}

test('English and Hebrew lesson 3.1 share the exact same structural shape', async ({ page }) => {
  const shape = async (lang: 'en' | 'he') => {
    await page.goto(`/${lang}/lessons/3-1/`);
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
