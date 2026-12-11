/**
 * The platform pages around the lesson, in both languages: practice, module test, my path, formula
 * sheet, glossary, summary, workbook, and search. Each must be in its language, fit the screen and
 * run without console errors.
 */

import { expect, test, type Page } from '@playwright/test';
import { readdirSync, readFileSync } from 'node:fs';
import { hydrated, overflow } from './helpers';

const PAGE_BATCHES: ReadonlyArray<{ label: string; pages: readonly string[] }> = [
  {
    label: 'ch0–ch5',
    pages: [
      'practice/ch0/', 'test/ch0/', 'summary/ch0/', 'workbook/0-1/',
      'practice/ch1/', 'test/ch1/', 'summary/ch1/', 'workbook/1-1/',
      'practice/ch2/', 'test/ch2/', 'summary/ch2/', 'workbook/2-1/',
      'practice/ch3/', 'test/ch3/', 'summary/ch3/', 'workbook/3-1/',
      'practice/ch4/', 'test/ch4/', 'summary/ch4/', 'workbook/4-1/',
      'practice/ch5/', 'test/ch5/', 'summary/ch5/', 'workbook/5-1/',
    ],
  },
  {
    label: 'ch6–ch11',
    pages: [
      'practice/ch6/', 'test/ch6/', 'summary/ch6/', 'workbook/6-1/',
      'practice/ch7/', 'test/ch7/', 'summary/ch7/', 'workbook/7-1/',
      'practice/ch8/', 'test/ch8/', 'summary/ch8/', 'workbook/8-1/',
      'practice/ch9/', 'test/ch9/', 'summary/ch9/', 'workbook/9-1/',
      'practice/ch10/', 'test/ch10/', 'summary/ch10/', 'workbook/10-1/',
      'practice/ch11/', 'test/ch11/', 'summary/ch11/', 'workbook/11-1/',
    ],
  },
  {
    label: 'ch12–ch16 & global',
    pages: [
      'practice/ch12/', 'test/ch12/', 'summary/ch12/', 'workbook/12-1/',
      'practice/ch13/', 'test/ch13/', 'summary/ch13/', 'workbook/13-1/',
      'practice/ch14/', 'test/ch14/', 'summary/ch14/', 'workbook/14-1/',
      'practice/ch15/', 'test/ch15/', 'summary/ch15/', 'workbook/15-1/',
      'practice/ch16/', 'test/ch16/', 'summary/ch16/', 'workbook/16-1/',
      'me/', 'formulas/', 'glossary/', 'search/',
    ],
  },
];

const occurrences = (dir: string, re: RegExp): number =>
  readdirSync(dir, { withFileTypes: true }).reduce((n, e) => {
    const path = `${dir}/${e.name}`;
    if (e.isDirectory()) return n + occurrences(path, re);
    return /\.(ya?ml|mdx)$/.test(e.name) ? n + (readFileSync(path, 'utf8').match(re) ?? []).length : n;
  }, 0);

const errorsOf = (page: Page) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  return errors;
};

for (const lang of ['en', 'he'] as const) {
  for (const { label, pages } of PAGE_BATCHES) {
    test(`platform pages (${label}) render in ${lang}, fit the screen and link to their translation`, async ({ page }) => {
      test.slow();
      const errors = errorsOf(page);
      for (const p of pages) {
        await page.goto(`/${lang}/${p}`);
        await expect(page.locator('html')).toHaveAttribute('lang', lang);
        await expect(page.locator('.lang-switch')).toHaveAttribute('href', `/${lang === 'en' ? 'he' : 'en'}/${p}`);
        expect(await overflow(page), p).toBe(0);
      }
      expect(errors).toEqual([]);
    });
  }

  test(`the module test runs and reports, in ${lang}`, async ({ page }) => {
    await page.goto(`/${lang}/test/ch0/?seed=7`);
    const intro = page.locator('[data-phase="intro"]');
    await hydrated(intro);
    await intro.locator('.btn.primary').click();
    const run = page.locator('[data-phase="running"]');
    await expect(run.locator('.test-q').first()).toBeVisible();
    // every objective of Module 00 (6 objectives) is covered at least once
    expect(await run.locator('.test-q').count()).toBeGreaterThanOrEqual(6);
    await run.locator('.test-bar .btn.primary').click();
    await expect(page.locator('[data-testid="score"]')).toHaveText(/^0\/\d+$/);
    await expect(page.locator('.report-table tbody tr')).toHaveCount(6);
  });

  test(`a wrong answer that names a misconception shows up on my path, in ${lang}`, async ({ page }) => {
    await page.goto(`/${lang}/practice/ch0/`);
    const card = page.locator('[data-qid="Q-0.1-bias-shift"]');
    await card.scrollIntoViewIfNeeded();
    await hydrated(card);
    // answer the clockwise-rotation distractor twice -> MC-bias-rotates-boundary becomes active
    for (let k = 0; k < 2; k++) {
      const choice = card.locator('.q-choice', { hasText: lang === 'en' ? 'rotates clockwise' : 'עם כיוון השעון' });
      await choice.click();
      await card.locator('.q-actions .btn.primary').first().click();
      if (k === 0) await card.locator('.q-feedback .btn.primary').click();
    }
    await page.goto(`/${lang}/me/`);
    await expect(page.locator('[data-misconception="MC-bias-rotates-boundary"] a')).toHaveAttribute('href', `/${lang}/lessons/0-1/#geometry`);
  });

  test(`the workbook holds ten problems and two sourced challenges, linked from the lesson, in ${lang}`, async ({ page }) => {
    await page.goto(`/${lang}/lessons/0-1/`);
    await page.locator('.lesson-workbook a').click();
    await expect(page).toHaveURL(new RegExp(`/${lang}/workbook/0-1/$`));
    await expect(page.locator('[data-workbook-item]')).toHaveCount(12);
    await expect(page.locator('.wb-source a')).toHaveCount(2);
    const first = page.locator('[data-workbook-item="W-0.1-02"]');
    await first.locator('.wb-solution summary').click();
    await expect(first.locator('.sol-step').last()).toBeVisible();
  });

  test(`a review problem's open part reveals its model solution and scores the rubric, in ${lang}`, async ({ page }) => {
    await page.goto(`/${lang}/practice/ch0/`);
    await expect(page.locator('.bagrut')).toHaveCount(4);
    const part = page.locator('[data-qid="Q-0-bagrut-1"] .open-part');
    await part.scrollIntoViewIfNeeded();
    await hydrated(part);
    await part.locator('textarea').fill('x_perp = x - ((w.x + b) / ||w||^2) w');
    await part.locator('.q-actions .btn.primary').click();
    await expect(part.locator('.open-steps li[data-kind="limit"]')).toBeVisible();
    for (const box of await part.locator('.open-rubric input').all()) await box.check();
    await part.locator('.q-actions .btn.primary').click();
    await expect(part.locator('.q-feedback.ok')).toBeVisible();
  });
}

test('the glossary lists every term, in each language', async ({ page }) => {
  for (const lang of ['en', 'he']) {
    await page.goto(`/${lang}/glossary/`);
    await expect(page.locator('[data-term]')).toHaveCount(occurrences('src/content/glossary', /^- id:/gm));
  }
});

test('the formula sheet collects the lesson’s formula cards', async ({ page }) => {
  for (const lang of ['en', 'he']) {
    await page.goto(`/${lang}/formulas/`);
    await expect(page.locator('.formula-card')).toHaveCount(occurrences(`src/content/lessons/${lang}`, /<Formula\b/g));
  }
});

test('search finds lessons in each language', async ({ page }) => {
  for (const [lang, q, slug] of [
    ['en', 'Novikoff', '0-1'],
    ['he', 'נוביקוב', '0-1'],
    ['en', 'backpropagation', '1-1'],
    ['he', 'קרוסלת', '7-1'],
  ]) {
    await page.goto(`/${lang}/search/`);
    const box = page.locator('#q');
    await expect(box).toBeEnabled({ timeout: 15_000 });
    await box.fill(q);
    await expect(page.locator(`.search-results a[href="/${lang}/lessons/${slug}/"]`)).toBeVisible();
  }
});
