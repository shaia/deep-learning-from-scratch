/**
 * The course map: every module of Deep Learning From Scratch (00–16), in both languages, and the
 * objectives of every written lesson.
 *
 * The curriculum follows Ilya Sutskever's reading list with the 1943–2006 prehistory prepended
 * (see docs/CURRICULUM.md). Each module is a chapter here and its first lesson is <module>.1:
 * module 00 ("The Perceptron") is lesson 0.1. A module may later split into several lessons
 * (0.1, 0.2, …) without renumbering anything.
 *
 * Objective texts are plain text (lesson header, progress, test report): no TeX. A formula inside
 * Hebrew is wrapped in U+2066 … U+2069 so the bidi algorithm keeps it in reading order.
 */

import type { Lang } from './i18n';

export type Text = Record<Lang, string>;

export interface Objective {
  id: string;
  text: Text;
}

export interface PlannedLesson {
  id: string;
  title: Text;
  objectives: Objective[];
}

export type Part = 'foundations' | 'vision' | 'sequences' | 'transformers' | 'generative';

export interface Chapter {
  /** the module number (0–16) */
  n: number;
  part: Part;
  title: Text;
  lessons: PlannedLesson[];
}

export const PARTS: Record<Part, Text> = {
  foundations: { en: 'Era 0 — Foundations & prehistory (1943–2006)', he: 'עידן 0 — יסודות ופרה-היסטוריה (1943–2006)' },
  vision: { en: 'Era 1 — The vision revolution (1998–2015)', he: 'עידן 1 — מהפכת הראייה הממוחשבת (1998–2015)' },
  sequences: { en: 'Era 2 — Sequences (1986–2015)', he: 'עידן 2 — מודלים של רצפים (1986–2015)' },
  transformers: { en: 'Era 3 — Transformers & scale (2017–2020)', he: 'עידן 3 — טרנספורמרים וקנה מידה (2017–2020)' },
  generative: { en: 'Era 4 — Generative & representation models', he: 'עידן 4 — מודלים גנרטיביים וייצוגים' },
};

const LRI = '⁦';
const PDI = '⁩';
const f = (formula: string) => `${LRI}${formula}${PDI}`;

/** A module not yet ported to this platform: one planned lesson, titled like the module. */
const planned = (n: number, part: Part, en: string, he: string): Chapter => ({
  n,
  part,
  title: { en, he },
  lessons: [{ id: `${n}.1`, title: { en, he }, objectives: [] }],
});

export const chapters: Chapter[] = [
  {
    n: 0,
    part: 'foundations',
    title: { en: 'The Perceptron', he: 'הפרצפטרון' },
    lessons: [
      {
        id: '0.1',
        title: { en: 'The Perceptron: one line that learns, and the XOR wall', he: 'הפרצפטרון: קו אחד שלומד, וקיר ה-XOR' },
        objectives: [
          {
            id: 'OBJ-0.1-1',
            text: {
              en: 'Explain the McCulloch–Pitts threshold neuron (z = w·x + b, firing when z ≥ 0) and construct weights and bias for AND, OR, NOT, and NAND logic gates.',
              he: `להסביר את נוירון הסף של מקאלוך-פיטס (${f('z = w·x + b')}, יורה כאשר ${f('z ≥ 0')}) ולבנות משקולות והטיה עבור שערי הלוגיקה ${f('AND, OR, NOT, NAND')}.`,
            },
          },
          {
            id: 'OBJ-0.1-2',
            text: {
              en: 'Interpret the geometry of a linear decision boundary: w as its normal vector, b as the shift off the origin, and z / ‖w‖ as the signed perpendicular distance from a point to the line.',
              he: `לפרש את הגאומטריה של גבול החלטה לינארי: ${f('w')} כווקטור הנורמל, ${f('b')} כהסטה מראשית הצירים, ו-${f('z / ‖w‖')} כמרחק האנכי המכוון מנקודה אל הקו.`,
            },
          },
          {
            id: 'OBJ-0.1-3',
            text: {
              en: 'Apply Rosenblatt’s learning rule (w ← w + η(y − ŷ)x, b ← b + η(y − ŷ)) by hand and show that every mistake update moves the pre-activation z of that point toward the correct side.',
              he: `ליישם ביד את כלל הלמידה של רוזנבלט (${f('w ← w + η(y − ŷ)x')}, ${f('b ← b + η(y − ŷ)')}) ולהראות שכל עדכון על טעות מזיז את קדם-האקטיבציה ${f('z')} של אותה נקודה אל הצד הנכון.`,
            },
          },
          {
            id: 'OBJ-0.1-4',
            text: {
              en: 'State and prove Novikoff’s Perceptron Convergence Theorem (k ≤ (R / γ)²), and explain how the mistake bound depends on the data radius R, the margin γ, the dimension, and the dataset size.',
              he: `לנסח ולהוכיח את משפט ההתכנסות של נוביקוב (${f('k ≤ (R / γ)²')}), ולהסביר כיצד חסם הטעויות תלוי ברדיוס הנתונים ${f('R')}, בשוליים ${f('γ')}, בממד ובגודל המדגם.`,
            },
          },
          {
            id: 'OBJ-0.1-5',
            text: {
              en: 'Prove algebraically and geometrically why no single perceptron can compute XOR, and explain why escaping the XOR wall requires stacked layers with a rule for training hidden weights.',
              he: `להוכיח אלגברית וגאומטרית מדוע שום פרצפטרון יחיד אינו יכול לחשב ${f('XOR')}, ולהסביר מדוע יציאה מקיר ה-${f('XOR')} מחייבת שכבות מוערמות וכלל לאימון משקולות נסתרות.`,
            },
          },
          {
            id: 'OBJ-0.1-6',
            text: {
              en: 'Verify a perceptron implementation across C, Python, and TypeScript using a deterministic RNG, and distinguish linearly separable convergence from non-separable oscillation.',
              he: `לאמת מימוש של פרצפטרון בין ${f('C')}, פייתון ו-${f('TypeScript')} בעזרת מחולל פסאודו-אקראי דטרמיניסטי, ולהבחין בין התכנסות על נתונים פרידים לינארית לבין תנודה על נתונים שאינם פרידים.`,
            },
          },
        ],
      },
    ],
  },
  planned(1, 'foundations', 'MLP + Backpropagation', 'רשת רב-שכבתית ופיעפוע לאחור'),
  planned(2, 'foundations', 'Making deep nets trainable', 'הפיכת רשתות עמוקות לברות-אימון'),
  planned(3, 'vision', 'Convolutions & LeNet-5', 'קונבולוציות ו-LeNet-5'),
  planned(4, 'vision', 'AlexNet', 'AlexNet'),
  planned(5, 'vision', 'ResNet', 'ResNet וחיבורי שארית'),
  planned(6, 'sequences', 'Recurrent Neural Networks (RNN)', 'רשתות נוירונים חוזרות (RNN)'),
  planned(7, 'sequences', 'Long Short-Term Memory (LSTM)', 'זיכרון ארוך-קצר טווח (LSTM)'),
  planned(8, 'sequences', 'RNN Regularization', 'רגולריזציה ברשתות חוזרות'),
  planned(9, 'sequences', 'Seq2Seq', 'רצף-לרצף (Seq2Seq)'),
  planned(10, 'sequences', 'Attention', 'מנגנון הקשב (Attention)'),
  planned(11, 'sequences', 'Pointer Networks', 'רשתות מצביע (Pointer Networks)'),
  planned(12, 'sequences', 'Order Matters: Seq2Seq for Sets', 'סדר משנה: Seq2Seq לקבוצות'),
  planned(13, 'transformers', 'The Transformer', 'הטרנספורמר'),
  planned(14, 'transformers', 'Scaling Laws', 'חוקי קנה מידה'),
  planned(15, 'transformers', 'GPipe & Pipeline Parallelism', 'GPipe ומקביליות צינור'),
  planned(16, 'generative', 'VAE → Variational Lossy Autoencoder', 'מקודד אוטומטי וריאציוני (VAE → VLAE)'),
];

/** "0.1" → "0-1", the lesson's path segment. */
export const lessonSlug = (id: string) => id.replace('.', '-');

/** A module number as the book prints it: 0 → "00", 7 → "07". */
export const moduleNumber = (n: number) => String(n).padStart(2, '0');

export function chapterOf(id: string): Chapter | undefined {
  const n = Number(id.split('.')[0]);
  return chapters.find((c) => c.n === n);
}

/** All planned lessons in course order. */
export const lessonOrder: PlannedLesson[] = chapters.flatMap((c) => c.lessons);

/** Every objective of the course, by id. */
export const objectiveById: Map<string, Objective & { lesson: string }> = new Map(
  lessonOrder.flatMap((l) => l.objectives.map((o) => [o.id, { ...o, lesson: l.id }] as const)),
);

/** The objectives of one chapter, in course order. */
export const chapterObjectives = (n: number): Objective[] =>
  (chapters.find((c) => c.n === n)?.lessons ?? []).flatMap((l) => l.objectives);
