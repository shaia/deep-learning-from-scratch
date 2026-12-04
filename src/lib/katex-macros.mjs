// Project-wide TeX macros shared between Astro's rehype-katex pipeline and src/lib/tex.ts.
// Plain .mjs so astro.config.mjs can import it as well as TypeScript code.
// KaTeX may mutate a macros object it is given, so every render gets a fresh copy: katexMacros().
const MACROS = {
  '\\R': '\\mathbb{R}',
  '\\yhat': '\\hat{y}',
};

export const katexMacros = () => ({ ...MACROS });
