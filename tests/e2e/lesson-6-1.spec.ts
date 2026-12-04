/**
 * End-to-end verification of Lesson 6.1 (RNN) in both English and Hebrew:
 * language & direction, zero horizontal overflow, live Echo figure canvas inks, step walk drives
 * the figure without errors, live accuracy & lag-gradient readouts reflect the math core, a check
 * question grades and writes progress to localStorage, and the English/Hebrew pages match in shape.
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
  test(`lesson 6.1 renders in ${lang}, inks fig-6-1a, walks steps, and records progress`, async ({ page }) => {
    const errors = errorsOf(page);
    await page.goto(`/${lang}/lessons/6-1/`);
    await expect(page.locator('html')).toHaveAttribute('lang', lang);
    await expect(page.locator('html')).toHaveAttribute('dir', lang === 'he' ? 'rtl' : 'ltr');
    expect(await overflow(page)).toBe(0);

    // Live Echo & BPTT figure hydrates and inks pixels onto its canvas
    const fig = page.locator('#fig-6-1a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas'));
    await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(200);

    // Walk every scrollytelling step without errors
    const count = await walkSteps(page);
    expect(count).toBe(9);

    // Freeze steps so scrolling doesn't reset the figure during readout verification
    await freezeSteps(page);
    await fig.scrollIntoViewIfNeeded();
    await fig.locator('button.tool[aria-label]').first().click(); // reset to d=3, Full BPTT, rho=1.0, steps=0
    await expect(fig.locator('[data-testid="rnn-acc"]')).toHaveText(/^\d+%$/);
    await expect(fig.locator('[data-testid="rnn-grad"]')).toHaveText(/\d/);
    await expect(fig.locator('[data-testid="rnn-grad"]')).not.toHaveText('0.000');

    // Grade a check question and verify progress persistence
    const card = page.locator('[data-qid="Q-6.1-weight-sharing"]');
    await card.scrollIntoViewIfNeeded();
    await hydrated(card);
    await card.locator('.q-choice').first().click();
    await card.locator('.q-actions .btn.primary').first().click();
    await expect(card.locator('.q-feedback')).toBeVisible();
    const p = await progress(page);
    expect(p?.attempts?.length).toBeGreaterThanOrEqual(1);

    // Video and Lab card are present
    await expect(page.locator('[data-video="media/06-rnn.mp4"] video source')).toHaveAttribute('src', '/media/06-rnn.mp4');
    await expect(page.locator('[data-lab="06-rnn"] a')).toHaveCount(4);

    expect(errors).toEqual([]);
  });
}

test('English and Hebrew lesson 6.1 share the exact same structural shape', async ({ page }) => {
  const shape = async (lang: 'en' | 'he') => {
    await page.goto(`/${lang}/lessons/6-1/`);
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
