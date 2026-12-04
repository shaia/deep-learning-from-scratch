/**
 * End-to-end verification of Lesson 0.1 (The Perceptron) in both English and Hebrew:
 * language & direction, zero horizontal overflow, every live figure canvas inks, step walk drives
 * figures without errors, live geometry readout matches the math core, a check question grades and
 * writes progress to localStorage, and the English/Hebrew pages match part for part.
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
  test(`lesson 0.1 renders in ${lang}, inks all three figures, walks steps, and records progress`, async ({ page }) => {
    const errors = errorsOf(page);
    await page.goto(`/${lang}/lessons/0-1/`);
    await expect(page.locator('html')).toHaveAttribute('lang', lang);
    await expect(page.locator('html')).toHaveAttribute('dir', lang === 'he' ? 'rtl' : 'ltr');
    expect(await overflow(page)).toBe(0);

    // All three live figures hydrate and ink pixels onto their canvases
    for (const figId of ['fig-0-1a', 'fig-0-1b', 'fig-0-1c']) {
      const fig = page.locator(`#${figId}`);
      await fig.scrollIntoViewIfNeeded();
      await hydrated(fig.locator('canvas'));
      await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(200);
    }

    // Walk every scrollytelling step without errors
    const count = await walkSteps(page);
    expect(count).toBe(12);

    // Freeze steps so scrolling doesn't reset the geometry figure during readout check
    await freezeSteps(page);
    const geom = page.locator('#fig-0-1b');
    await geom.scrollIntoViewIfNeeded();
    await geom.locator('button.tool[aria-label]').first().click(); // reset to w=(2.5,1.5), b=0, x=(-1.5,2.2)
    // z = 2.5*(-1.5) + 1.5*(2.2) = -3.75 + 3.30 = -0.45
    await expect(geom.locator('[data-testid="geom-z"]')).toContainText('0.45');

    // Grade a check question and verify progress persistence
    const card = page.locator('[data-qid="Q-0.1-gate-nand"]');
    await card.scrollIntoViewIfNeeded();
    await hydrated(card);
    await card.locator('.q-choice').first().click();
    await card.locator('.q-actions .btn.primary').first().click();
    await expect(card.locator('.q-feedback')).toBeVisible();
    const p = await progress(page);
    expect(p?.attempts?.length).toBeGreaterThanOrEqual(1);

    // Video and Lab card are present
    await expect(page.locator('[data-video="media/00-perceptron.mp4"] video source')).toHaveAttribute('src', '/media/00-perceptron.mp4');
    await expect(page.locator('[data-lab="00-perceptron"] a')).toHaveCount(4);

    expect(errors).toEqual([]);
  });
}

test('English and Hebrew lesson 0.1 share the exact same structural shape', async ({ page }) => {
  const shape = async (lang: 'en' | 'he') => {
    await page.goto(`/${lang}/lessons/0-1/`);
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
