/**
 * End-to-end verification of Lesson 14.1 (Scaling Laws) in both English and Hebrew:
 * language & direction, zero horizontal overflow, live ScalingLawsLab canvas inks, step walk
 * runs without errors, live readouts display loss/params/tokens/gap cleanly, a check question
 * grades and persists progress, and EN/HE pages match part for part.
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
  test(`lesson 14.1 renders in ${lang}, inks fig-14-1a, walks steps, and records progress`, async ({ page }) => {
    const errors = errorsOf(page);
    await page.goto(`/${lang}/lessons/14-1/`);
    await expect(page.locator('html')).toHaveAttribute('lang', lang);
    await expect(page.locator('html')).toHaveAttribute('dir', lang === 'he' ? 'rtl' : 'ltr');
    expect(await overflow(page)).toBe(0);

    const source = page.locator('figure[data-video="media/14-scaling-laws.mp4"] video source');
    await expect(source).toHaveAttribute('src', /\/media\/14-scaling-laws\.mp4$/);
    const video = await page.request.head((await source.getAttribute('src'))!);
    expect(video.ok()).toBe(true);
    expect(video.headers()['content-type']).toContain('video/mp4');

    // Live figure hydrates and inks pixels onto its canvas
    const fig = page.locator('#fig-14-1a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas'));
    await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(200);

    // Walk every scrollytelling step without errors
    const count = await walkSteps(page);
    expect(count).toBe(9);

    // Freeze steps, reset figure, and verify initial readouts
    await freezeSteps(page);
    const fit = page.locator('#fig-14-1b');
    await fit.scrollIntoViewIfNeeded();
    await hydrated(fit.locator('svg').first());
    await fit.locator('.toggle').last().click();
    const points = fit.getByRole('slider').first();
    await points.press('End');
    await expect(fit.getByTestId('fit-gamma')).toHaveText('0.783');
    await points.press('ArrowLeft');
    await points.press('ArrowLeft');
    await expect(fit.getByTestId('fit-error')).toHaveText('0.0323');
    await fit.locator('.toggle').first().click();
    await expect(fit.locator('.toggle').first()).toHaveAttribute('aria-pressed', 'true');
    await fig.scrollIntoViewIfNeeded();
    await fig.locator('button.tool[aria-label]').first().click();
    await expect(fig.locator('[data-testid="scale-loss"]')).toBeVisible();
    await expect(fig.locator('[data-testid="scale-params"]')).toBeVisible();
    await expect(fig.getByTestId('scale-total')).toHaveText('1.00e+23');
    await fig.getByRole('slider').last().press('End');
    await expect(fig.getByTestId('scale-total')).toHaveText('1.25e+24');

    // Grade a check question and verify progress persistence
    const card = page.locator('[data-qid="Q-14.1-floor-E"]');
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

test('English and Hebrew lesson 14.1 share the exact same structural shape', async ({ page }) => {
  const shape = async (lang: 'en' | 'he') => {
    await page.goto(`/${lang}/lessons/14-1/`);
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
