# Porting a Deep Learning From Scratch module

How one module (`00`–`16`) becomes a bilingual lesson on the Astro 7 "living book" platform, in
English and Hebrew. **Module 00 (The Perceptron)** is the reference pilot
([src/content/lessons/en/ch0/0-1-perceptron.mdx](../src/content/lessons/en/ch0/0-1-perceptron.mdx)
and all companion files listed below).

The content linter (`npm run lint:content`, [scripts/lint-content.ts](../scripts/lint-content.ts))
enforces every structural and English/Hebrew parity rule. This guide covers where existing material
comes from, how numbers are verified against C and Python, and the order of work.

## Sources for Modules 01–07 (already written)

Modules `00`–`07` already have C, Python, notebooks, assignments, tests, Manim animations, and
legacy blog posts/widgets:

| Artifact | Where it lives |
|---|---|
| C, Python, notebooks, assignments, agreement tests | `topics/NN-name/` (right in this repo) |
| Shared `nanograd` C & Python libraries | `lib/c/nanograd/`, `lib/python/nanograd/` |
| Rendered Manim MP4s & figures | `public/media/NN-*.mp4`, `public/media/NN-*.png` |
| Legacy Astro 4 blog post & vanilla TS widgets (`*Core.ts`) | Git history before migration, e.g. `git show 6121a6e:site/src/content/posts/NN-name.mdx` and `git show 6121a6e:site/src/components/viz/<widget>Core.ts` |
| Curriculum & paper references | `docs/CURRICULUM.md`, `docs/references/papers.md` |

Modules `08`–`16` are authored directly for this platform alongside their `topics/NN-name/` C/Python
implementations.

## Mapping one module to the living book

- **Module NN is chapter N, lesson N.1** (e.g. Module 01 → chapter `1`, lesson `1.1`). Objectives
  become `OBJ-N.1-k`, listed identically in [src/course.ts](../src/course.ts) and in both lessons'
  frontmatter. Plain text only (no TeX); wrap inline formulas inside Hebrew in `⁦…⁩` (U+2066…U+2069).
- **Computational core in TypeScript (`src/dl/<module>.ts`)**: port the module's toy models,
  datasets, and verification metrics from `topics/NN-name/` (and legacy `*Core.ts`) into pure
  TypeScript with Vitest tests in `tests/dl/<module>.test.ts`.
  - Where the C/Python module uses the deterministic 64-bit LCG, match it bit-for-bit via `BigInt`
    (as in `src/dl/perceptron.ts`) and assert agreement to `1e-9`–`1e-12`.
  - For general interactive sampling, use `uniform(seed)` (`sfc32` in `src/dl/perceptron.ts`); never
    `mulberry32` or `Math.random`.
- **Live figures (`src/sims/*.tsx` + `.astro`)**: convert legacy `*Core.ts` / `*Widget.astro`
  widgets into Preact `SimShell` islands driven by `<Step fig="fig-N-1a" set={{ ... }}>` via
  `subscribeSteps` and `useFigureCanvas`. Never rely on colour alone (pair colours with glyphs or
  labels). Heavy training sweeps belong in a Web Worker.
- **Lesson MDX (`src/content/lessons/<en|he>/chN/N-1-<slug>.mdx`)**:
  - Structure in template order: `<Hook>`, `<Predict>`, `<Explore>`, `<Explain>`, six `<Example>`
    blocks (each with `**Limit check:**` / `**בדיקת גבולות:**`), `<Check>`, and `<Summary>` (with
    `<Revisit>`).
  - Include concise C and Python code excerpts side by side, a `<Lab topic="NN-name" />` card
    linking to the repo's notebook, assignment, C, and Python files, and `<Video src="media/NN-….mp4" />`
    where a Manim animation exists.
- **Question bank (`src/content/questions/<en|he>/chN/N-1.yaml`)**: at least 3 questions per
  objective, at least 1 qualitative per objective, all three levels (`basic`, `mid`, `bagrut`)
  present, and every module misconception detected by at least one distractor.
- **Review problems (`src/content/questions/<en|he>/chN/bagrut.yaml`)**: 4 multi-part problems
  (`Q-N-bagrut-1..4`), 25 points each, at least 13 points in open parts, last part open with a
  `limit` step and rubric (`>= 2` items).
- **Workbook (`src/content/workbook/<en|he>/N-1.yaml`)**: 10 practice problems (`>= 2` per level,
  `>= 3` qualitative, every objective covered) + 2 challenge problems adapted from primary papers or
  university problem sets actually opened and read.
- **Summary (`src/content/summaries/<en|he>/chN.mdx`)**: the five fixed `##` headings, matching
  `<Formula>` cards and `<LessonLink>` anchors across both languages.
- **Glossary (`src/content/glossary/N-1.yaml`)** and **Misconceptions (`src/content/misconceptions/N-1.yaml`)**:
  glossary ids are global — reuse earlier `<Term id="..." />` definitions rather than duplicating.
- **E2E tests**: add `tests/e2e/lesson-N-1.spec.ts` (following `lesson-0-1.spec.ts`) and add the
  module's four platform routes (`practice/chN/`, `test/chN/`, `summary/chN/`, `workbook/N-1/`) to
  `PAGES` in `tests/e2e/pages.spec.ts`.

## Verification gates

Every module PR must pass all five gates before merge:

```powershell
npm run lint:content   # schemas, TeX, objectives, completeness, and en/he parity
npm test               # Vitest DL math + platform unit tests
npx astro check        # TypeScript and Astro component checks
npm run build          # Astro static site + Pagefind bilingual search index
npx playwright test    # Desktop + Mobile E2E in both English and Hebrew
```
