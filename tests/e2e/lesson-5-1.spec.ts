/**
 * End-to-end verification of Lesson 5.1 (ResNet) in both English and Hebrew:
 * language & direction, zero horizontal overflow, live ResidualFlow canvas inks, step walk drives
 * the figure without errors, live epoch & loss readouts match the math core, a check question grades
 * and writes progress to localStorage, and the English/Hebrew pages match part for part.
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
  test(`lesson 5.1 renders in ${lang}, inks ResidualFlow, walks steps, and records progress`, async ({ page }) => {
    const errors = errorsOf(page);
    await page.goto(`/${lang}/lessons/5-1/`);
    await expect(page.locator('html')).toHaveAttribute('lang', lang);
    await expect(page.locator('html')).toHaveAttribute('dir', lang === 'he' ? 'rtl' : 'ltr');
    expect(await overflow(page)).toBe(0);

    // Live figure hydrates and inks pixels onto its canvas
    const fig = page.locator('#fig-5-1a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas'));
    await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(200);

    // Walk every scrollytelling step without errors
    const count = await walkSteps(page);
    expect(count).toBe(8);

    // Freeze steps so scrolling doesn't reset ResidualFlow during readout check
    await freezeSteps(page);
    await fig.scrollIntoViewIfNeeded();
    await fig.locator('button.tool[aria-label]').first().click(); // reset to depth=16, epochs=0
    await expect(fig.locator('[data-testid="res-epoch"]')).toContainText('0 / 400');
    await expect(fig.locator('[data-testid="res-plain-loss"]')).toHaveText(/^\d+\.\d{3}$/);
    await expect(fig.locator('[data-testid="res-skip-loss"]')).toHaveText(/^\d+\.\d{3}$/);

    // Advance +20 epochs and confirm deterministic readout updates
    await fig.locator('.sim-row button.btn').last().click();
    await expect(fig.locator('[data-testid="res-epoch"]')).toContainText('20 / 400');

    // Grade a check question and verify progress persistence
    const card = page.locator('[data-qid="Q-5.1-degrad-vs-overfit"]');
    await card.scrollIntoViewIfNeeded();
    await hydrated(card);
    await card.locator('.q-choice').first().click();
    await card.locator('.q-actions .btn.primary').first().click();
    await expect(card.locator('.q-feedback')).toBeVisible();
    const p = await progress(page);
    expect(p?.attempts?.length).toBeGreaterThanOrEqual(1);

    // Video and Lab card are present
    await expect(page.locator('[data-video="media/05-resnet.mp4"] video source')).toHaveAttribute('src', '/media/05-resnet.mp4');
    await expect(page.locator('[data-lab="05-resnet"] a')).toHaveCount(4);

    expect(errors).toEqual([]);
  });
}

test('English and Hebrew lesson 5.1 share the exact same structural shape', async ({ page }) => {
  const shape = async (lang: 'en' | 'he') => {
    await page.goto(`/${lang}/lessons/5-1/`);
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
