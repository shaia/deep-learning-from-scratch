/**
 * End-to-end verification of Lesson 2.1 (Making deep nets trainable) in both English and Hebrew:
 * language & direction, zero horizontal overflow, live OptimizerRace canvas inks, step walk drives
 * the figure without errors, stepping updates the deterministic readout, a check question grades
 * and persists progress to localStorage, and the English/Hebrew pages match part for part.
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
  test(`lesson 2.1 renders in ${lang}, inks OptimizerRace, walks steps, and records progress`, async ({ page }) => {
    const errors = errorsOf(page);
    await page.goto(`/${lang}/lessons/2-1/`);
    await expect(page.locator('html')).toHaveAttribute('lang', lang);
    await expect(page.locator('html')).toHaveAttribute('dir', lang === 'he' ? 'rtl' : 'ltr');
    expect(await overflow(page)).toBe(0);

    // Live OptimizerRace figure hydrates and inks pixels onto its canvas
    const fig = page.locator('#fig-2-1a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas'));
    await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(200);

    // Walk every scrollytelling step without errors
    const count = await walkSteps(page);
    expect(count).toBe(6);

    // Freeze steps, reset to ravine start, advance +20 steps, and verify deterministic readout
    await freezeSteps(page);
    await fig.scrollIntoViewIfNeeded();
    await fig.locator('button.tool[aria-label]').first().click();
    await expect(fig.locator('[data-testid="opt-step"]')).toHaveText('0');
    const lossBefore = parseFloat((await fig.locator('[data-testid="opt-adam-loss"]').textContent()) ?? '99');

    // Click "+20 steps" button (third button in the action group: Play, Step, +20 steps)
    await fig.locator('.sim-controls button.btn').nth(2).click();
    await expect(fig.locator('[data-testid="opt-step"]')).toHaveText('20');
    const lossAfter = parseFloat((await fig.locator('[data-testid="opt-adam-loss"]').textContent()) ?? '99');
    expect(lossAfter).toBeLessThan(lossBefore);

    // Grade a check question and verify progress persistence
    const card = page.locator('[data-qid="Q-2.1-sigmoid-peak"]');
    await card.scrollIntoViewIfNeeded();
    await hydrated(card);
    await card.locator('.q-choice').first().click();
    await card.locator('.q-actions .btn.primary').first().click();
    await expect(card.locator('.q-feedback')).toBeVisible();
    const p = await progress(page);
    expect(p?.attempts?.length).toBeGreaterThanOrEqual(1);

    // Video and Lab card are present
    await expect(page.locator('[data-video="media/02-training-toolkit.mp4"] video source')).toHaveAttribute(
      'src',
      '/media/02-training-toolkit.mp4',
    );
    await expect(page.locator('[data-lab="02-training-toolkit"] a')).toHaveCount(4);

    expect(errors).toEqual([]);
  });
}

test('English and Hebrew lesson 2.1 share the exact same structural shape', async ({ page }) => {
  const shape = async (lang: 'en' | 'he') => {
    await page.goto(`/${lang}/lessons/2-1/`);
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
