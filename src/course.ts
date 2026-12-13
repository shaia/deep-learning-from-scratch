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
  {
    n: 1,
    part: 'foundations',
    title: { en: 'MLP + Backpropagation', he: 'רשת רב-שכבתית ופיעפוע לאחור' },
    lessons: [
      {
        id: '1.1',
        title: { en: 'MLP + Backpropagation: learning hidden representations', he: 'רשת רב-שכבתית ופיעפוע לאחור: למידת ייצוגים נסתרים' },
        objectives: [
          {
            id: 'OBJ-1.1-1',
            text: {
              en: 'Explain why gradient-based training of hidden layers requires a smooth nonlinearity (such as sigmoid) and a smooth loss (cross-entropy), rather than the zero-derivative step function.',
              he: 'להסביר מדוע אימון שכבות נסתרות בעזרת גרדיאנט דורש פונקציה לא-לינארית חלקה (כגון סיגמואיד) ופונקציית הפסד חלקה (אנטרופיה צולבת), ולא את פונקציית המדרגה שנגזרתה אפס.',
            },
          },
          {
            id: 'OBJ-1.1-2',
            text: {
              en: 'Derive the sigmoid derivative σ′(z) = σ(z)(1 − σ(z)) and show how binary cross-entropy with sigmoid simplifies the output error signal to δ = ŷ − y.',
              he: `לגזור את נגזרת הסיגמואיד ${f('σ′(z) = σ(z)(1 − σ(z))')} ולהראות כיצד אנטרופיה צולבת בינארית עם סיגמואיד מפשטת את אות השגיאה בפלט אל ${f('δ = ŷ − y')}.`,
            },
          },
          {
            id: 'OBJ-1.1-3',
            text: {
              en: 'Derive and apply the L-layer backpropagation equations to compute parameter gradients for every layer by reusing upstream error signals via the chain rule.',
              he: `לגזור וליישם את משוואות הפיעפוע לאחור לעומק ${f('L')} כדי לחשב גרדיאנטים לכל השכבות תוך שימוש חוזר באותות השגיאה בעזרת כלל השרשרת.`,
            },
          },
          {
            id: 'OBJ-1.1-4',
            text: {
              en: 'Explain why zero weight initialisation breaks learning in hidden layers through symmetry, and describe geometrically how hidden units fold XOR and two-moons into linearly separable space.',
              he: `להסביר מדוע אתחול משקולות באפס תוקע למידה בשכבות נסתרות בגלל סימטריה, ולתאר גאומטרית כיצד יחידות נסתרות מקפלות את ${f('XOR')} ואת שני הסהרונים למרחב פריד לינארית.`,
            },
          },
          {
            id: 'OBJ-1.1-5',
            text: {
              en: 'Verify analytic backpropagation gradients numerically using central finite differences (f(θ + ε) − f(θ − ε)) / (2ε) and diagnose implementation bugs from relative error.',
              he: `לאמת גרדיאנטים אנליטיים של פיעפוע לאחור באופן מספרי בעזרת הפרשים סופיים מרכזיים ${f('(f(θ + ε) − f(θ − ε)) / (2ε)')} ולאבחן שגיאות מימוש מתוך השגיאה היחסית.`,
            },
          },
        ],
      },
    ],
  },
  {
    n: 2,
    part: 'foundations',
    title: { en: 'Making deep nets trainable', he: 'הפיכת רשתות עמוקות לברות-אימון' },
    lessons: [
      {
        id: '2.1',
        title: { en: 'Making deep nets trainable: activations, init, optimizers & regularization', he: 'הפיכת רשתות עמוקות לברות-אימון: אקטיבציות, אתחול, אופטימיזטורים ורגולריזציה' },
        objectives: [
          {
            id: 'OBJ-2.1-1',
            text: {
              en: 'Compare sigmoid, tanh, and ReLU through their derivatives and explain how sigmoid’s maximum slope of 1/4 drives vanishing gradients in deep networks while ReLU preserves unit slope on positive inputs.',
              he: `להשוות בין סיגמואיד, ${f('tanh')} ו-${f('ReLU')} דרך הנגזרות שלהן ולהסביר כיצד שיפוע מרבי של ${f('1/4')} בסיגמואיד גורם לגרדיאנטים נעלמים ברשתות עמוקות בעוד ${f('ReLU')} שומרת על שיפוע יחידה בקלט חיובי.`,
            },
          },
          {
            id: 'OBJ-2.1-2',
            text: {
              en: 'Derive Xavier (Var(W) = 1 / n_in) and He (Var(W) = 2 / n_in) weight initialisation scales from variance preservation across layers, including the factor of 2 for ReLU.',
              he: `לגזור את קני המידה של אתחול קסבייר (${f('Var(W) = 1 / n_in')}) ואתחול הי (${f('Var(W) = 2 / n_in')}) משימור שונות לאורך שכבות, כולל גורם ה-2 עבור ${f('ReLU')}.`,
            },
          },
          {
            id: 'OBJ-2.1-3',
            text: {
              en: 'Trace the optimizer lineage from SGD to Momentum, RMSProp, and Adam (with bias correction), and explain how each overcomes ravine oscillation and mismatched coordinate curvatures.',
              he: `לעקוב אחר אבולוציית האופטימיזטורים מ-${f('SGD')} דרך תנע, ${f('RMSProp')} ועד ${f('Adam')} (עם תיקון הטיה), ולהסביר כיצד כל אחד מתמודד עם תנודות בנקיק ועם עקמומיות שונה בין צירים.`,
            },
          },
          {
            id: 'OBJ-2.1-4',
            text: {
              en: 'Apply L2 regularization (weight decay) and early stopping, and explain how shrinking weights trades training loss for lower generalization error.',
              he: `ליישם רגולריזציית ${f('L2')} (דעיכת משקולות) ועצירה מוקדמת, ולהסביר כיצד הקטנת משקולות מחליפה מעט הפסד אימון בשגיאת הכללה נמוכה יותר.`,
            },
          },
          {
            id: 'OBJ-2.1-5',
            text: {
              en: 'Design controlled ablations on deep networks and verify that a from-scratch Adam implementation matches reference frameworks across shared seeds.',
              he: `לתכנן ניסויי השמטה מבוקרים על רשתות עמוקות ולאמת שמימוש מאפס של ${f('Adam')} תואם לספריות ייחוס על אותם זרעים.`,
            },
          },
        ],
      },
    ],
  },
  {
    n: 3,
    part: 'vision',
    title: { en: 'Convolutions & LeNet-5', he: 'קונבולוציות ו-LeNet-5' },
    lessons: [
      {
        id: '3.1',
        title: { en: 'Convolutions & LeNet-5: locality, weight sharing, and im2col', he: 'קונבולוציות ו-LeNet-5: מקומיות, שיתוף משקולות ו-im2col' },
        objectives: [
          {
            id: 'OBJ-3.1-1',
            text: {
              en: 'Explain why flattening images into dense MLPs wastes parameters and breaks spatial structure, and how locality, weight sharing, and translation equivariance fix both.',
              he: 'להסביר מדוע שיטוח תמונות לרשת צפופה מבזבז פרמטרים ושובר מבנה מרחבי, וכיצד מקומיות, שיתוף משקולות ושוויון-הזזה פותרים את שניהם.',
            },
          },
          {
            id: 'OBJ-3.1-2',
            text: {
              en: 'Compute 2D multi-channel cross-correlation outputs, output spatial dimensions H_out = (H + 2P − K)/S + 1, and parameter counts for convolutional layers.',
              he: `לחשב פלט של קרוס-קורלציה דו-ממדית רב-ערוצית, ממדי פלט מרחביים ${f('H_out = (H + 2P − K)/S + 1')} ומספר פרמטרים בשכבות קונבולוציה.`,
            },
          },
          {
            id: 'OBJ-3.1-3',
            text: {
              en: 'Derive all three backward gradients of a convolutional layer (with respect to kernel weights, bias, and input activations) and explain how weight sharing sums gradients across spatial positions.',
              he: 'לגזור את כל שלושת הגרדיאנטים במעבר לאחור של שכבת קונבולוציה (לפי משקולות הגרעין, ההטיה והקלט) ולהסביר כיצד שיתוף משקולות סוכם גרדיאנטים על פני מיקומים מרחביים.',
            },
          },
          {
            id: 'OBJ-3.1-4',
            text: {
              en: 'Explain pooling (average and max), receptive-field growth across stacked layers, and how im2col turns convolution into a single matrix multiplication.',
              he: `להסביר איגום (ממוצע ומקסימום), גדילת שדה הקליטה לאורך שכבות מוערמות, וכיצד ${f('im2col')} הופך קונבולוציה לכפל מטריצות יחיד.`,
            },
          },
          {
            id: 'OBJ-3.1-5',
            text: {
              en: 'Describe the LeNet-5 architecture and explain why a convolutional network outperforms a larger MLP on MNIST with fewer than half the parameters.',
              he: `לתאר את ארכיטקטורת ${f('LeNet-5')} ולהסביר מדוע רשת קונבולוציה עולה על ${f('MLP')} גדול ממנה ב-${f('MNIST')} עם פחות ממחצית הפרמטרים.`,
            },
          },
        ],
      },
    ],
  },
  {
    n: 4,
    part: 'vision',
    title: { en: 'AlexNet', he: 'AlexNet' },
    lessons: [
      {
        id: '4.1',
        title: { en: 'AlexNet: scale, ReLU at depth, dropout, and augmentation', he: 'AlexNet: קנה מידה, ReLU בעומק, Dropout והגדלת נתונים' },
        objectives: [
          {
            id: 'OBJ-4.1-1',
            text: {
              en: 'Explain the three forces behind the 2012 ImageNet breakthrough (large labelled datasets, GPU compute, and architectural regularization) and compute feature-map sizes with stride, padding, and overlapping max-pooling.',
              he: `להסביר את שלושת הגורמים מאחורי פריצת הדרך של ${f('ImageNet')} ב-2012 (מאגרי נתונים גדולים, חישוב ב-${f('GPU')} ורגולריזציה ארכיטקטונית) ולחשב ממדי מפות מאפיינים עם פסיעה, ריפוד ואיגום מקסימום חופף.`,
            },
          },
          {
            id: 'OBJ-4.1-2',
            text: {
              en: 'Derive the forward and backward passes of inverted dropout (scaling active units by 1/(1 − p) during training) and explain why dropout suppresses co-adaptation and approximates an ensemble.',
              he: `לגזור את המעבר קדימה ולאחור של ${f('inverted dropout')} (הכפלת יחידות פעילות ב-${f('1/(1 − p)')} באימון) ולהסביר מדוע ${f('dropout')} מדכא תלות הדדית ומקרב אנסמבל.`,
            },
          },
          {
            id: 'OBJ-4.1-3',
            text: {
              en: 'Explain why replacing saturating tanh with ReLU dramatically accelerates deep convolutional training without vanishing gradients.',
              he: `להסביר מדוע החלפת ${f('tanh')} רוויה ב-${f('ReLU')} מאיצה דרמטית אימון של רשתות קונבולוציה עמוקות ללא גרדיאנטים נעלמים.`,
            },
          },
          {
            id: 'OBJ-4.1-4',
            text: {
              en: 'Explain how label-preserving data augmentation (random crops, horizontal flips, colour jitter) encodes domain symmetries and prevents wide networks from memorizing training examples.',
              he: 'להסביר כיצד הגדלת נתונים משמרת-תווית (חיתוכים אקראיים, שיקופים אופקיים ושינויי צבע) מקודדת סימטריות של התחום ומונעת מרשתות רחבות לשנן דוגמאות אימון.',
            },
          },
          {
            id: 'OBJ-4.1-5',
            text: {
              en: 'Distinguish memorization (overfitting) from generalization using train-vs-validation curves and evaluate the effect of dropout and augmentation on mirror-glyphs and CIFAR-10.',
              he: `להבחין בין שינון (התאמת יתר) לבין הכללה בעזרת עקומות אימון מול אימות ולהעריך את השפעת ${f('dropout')} והגדלת נתונים על סימנים משוקפים ועל ${f('CIFAR-10')}.`,
            },
          },
        ],
      },
    ],
  },
  {
    n: 5,
    part: 'vision',
    title: { en: 'ResNet', he: 'ResNet וחיבורי שארית' },
    lessons: [
      {
        id: '5.1',
        title: { en: 'ResNet: skip connections, batch normalization, and training 100+ layers', he: 'ResNet: חיבורי שארית, נרמול אצווה ואימון מעל 100 שכבות' },
        objectives: [
          {
            id: 'OBJ-5.1-1',
            text: {
              en: 'Distinguish the degradation problem (higher training error in deeper plain networks) from overfitting, and explain why plain deep networks struggle even to learn the identity map.',
              he: 'להבחין בין בעיית הדגרדציה (שגיאת אימון גבוהה יותר ברשתות רגילות עמוקות) לבין התאמת יתר, ולהסביר מדוע רשתות עמוקות רגילות מתקשות אפילו ללמוד את העתקת הזהות.',
            },
          },
          {
            id: 'OBJ-5.1-2',
            text: {
              en: 'Derive the forward and backward equations of a residual block y = x + F(x), showing how the additive +1 identity highway carries gradients cleanly across arbitrary depth.',
              he: `לגזור את משוואות המעבר קדימה ולאחור של בלוק שארית ${f('y = x + F(x)')}, ולהראות כיצד הנתיב החיבורי ${f('+1')} מוליך גרדיאנטים בצורה נקייה לאורך כל עומק.`,
            },
          },
          {
            id: 'OBJ-5.1-3',
            text: {
              en: 'Derive the Batch Normalization forward transform (mean, variance, normalization, affine γ and β) and explain why its backward pass couples samples within a mini-batch and switches to running statistics at inference.',
              he: `לגזור את טרנספורמציית המעבר קדימה של נרמול אצווה (ממוצע, שונות, נרמול ופרמטרים ${f('γ, β')}) ולהסביר מדוע המעבר לאחור קושר בין דוגמאות באצווה ובהסקה עוברים לסטטיסטיקות רצות.`,
            },
          },
          {
            id: 'OBJ-5.1-4',
            text: {
              en: 'Explain how residual networks handle spatial downsampling and channel changes (zero-padding or 1×1 projection shortcuts) and use global average pooling to eliminate huge dense heads.',
              he: `להסביר כיצד רשתות שארית מטפלות בהקטנת ממדים ושינוי ערוצים (ריפוד אפסים או היטל ${f('1×1')}) ומשתמשות באיגום ממוצע גלובלי כדי להחליף ראשים צפופים ענקיים.`,
            },
          },
          {
            id: 'OBJ-5.1-5',
            text: {
              en: 'Interpret gradient-shattering measurements and block-lesion experiments, explaining the view of a ResNet as an ensemble of many relatively short paths.',
              he: `לפרש מדידות ניפוץ גרדיאנטים וניסויי הסרת בלוקים, ולהסביר את התפיסה של ${f('ResNet')} כאנסמבל של נתיבים קצרים יחסית רבים.`,
            },
          },
        ],
      },
    ],
  },
  {
    n: 6,
    part: 'sequences',
    title: { en: 'Recurrent Neural Networks (RNN)', he: 'רשתות נוירונים חוזרות (RNN)' },
    lessons: [
      {
        id: '6.1',
        title: { en: 'RNN: recurrence, backpropagation through time, and the spectral wall', he: 'RNN: רקורסיה, פיעפוע לאחור בזמן וקיר הרדיוס הספקטרלי' },
        objectives: [
          {
            id: 'OBJ-6.1-1',
            text: {
              en: 'Write the Elman RNN recurrence h_t = tanh(W_xh x_t + W_hh h_{t−1} + b_h) and explain how sharing one set of weights across time handles variable-length sequences.',
              he: `לכתוב את נוסחת הרקורסיה של אלמן ${f('h_t = tanh(W_xh x_t + W_hh h_{t−1} + b_h)')} ולהסביר כיצד שיתוף משקולות בזמן מטפל ברצפים באורך משתנה.`,
            },
          },
          {
            id: 'OBJ-6.1-2',
            text: {
              en: 'Derive Backpropagation Through Time (BPTT) by unrolling the recurrence and summing parameter gradients across all time steps.',
              he: `לגזור פיעפוע לאחור בזמן (${f('BPTT')}) על ידי פרישת הרקורסיה וסכימת גרדיאנטי הפרמטרים על פני כל צעדי הזמן.`,
            },
          },
          {
            id: 'OBJ-6.1-3',
            text: {
              en: 'Explain why repeated multiplication by W_hh^T and diag(1 − h_t²) makes long-range gradients vanish or explode exponentially according to the spectral radius ρ(W_hh).',
              he: `להסביר מדוע כפל חוזר ב-${f('W_hh^T')} וב-${f('diag(1 − h_t²)')} גורם לגרדיאנטים ארוכי-טווח לדעוך או להתפוצץ מעריכית לפי הרדיוס הספקטרלי ${f('ρ(W_hh)')}.`,
            },
          },
          {
            id: 'OBJ-6.1-4',
            text: {
              en: 'Explain truncated BPTT (horizon K) and global gradient-norm clipping, and diagnose why clipping tames exploding cliffs without curing vanishing gradients.',
              he: `להסביר ${f('BPTT')} קטום (אופק ${f('K')}) וקטימת נורמת גרדיאנט גלובלית, ולאבחן מדוע קטימה מרסנת צוקי התפוצצות אך אינה מרפאת גרדיאנטים נעלמים.`,
            },
          },
          {
            id: 'OBJ-6.1-5',
            text: {
              en: 'Evaluate sequence models on echo-delay tasks, finite-state counting, and character-level language modelling (cross-entropy in nats/char and perplexity).',
              he: `להעריך מודלי רצפים על משימות הד-השהיה, מנייה כמכונת מצבים ומודל שפה ברמת תו (אנטרופיה צולבת ב-${f('nats/char')} ו-${f('perplexity')}).`,
            },
          },
        ],
      },
    ],
  },
  {
    n: 7,
    part: 'sequences',
    title: { en: 'Long Short-Term Memory (LSTM)', he: 'זיכרון ארוך-קצר טווח (LSTM)' },
    lessons: [
      {
        id: '7.1',
        title: { en: 'LSTM: gated memory cells and the constant error carousel', he: 'LSTM: תאי זיכרון מבוקרי-שערים וקרוסלת השגיאה הקבועה' },
        objectives: [
          {
            id: 'OBJ-7.1-1',
            text: {
              en: 'Write all four LSTM gate equations (i_t, f_t, o_t, g_t) and the additive cell update c_t = f_t ⊙ c_{t−1} + i_t ⊙ g_t, h_t = o_t ⊙ tanh(c_t), contrasting additive memory with an RNN’s overwrite.',
              he: `לכתוב את כל ארבע משוואות השערים של ${f('LSTM')} (${f('i_t, f_t, o_t, g_t')}) ואת עדכון התא החיבורי ${f('c_t = f_t ⊙ c_{t−1} + i_t ⊙ g_t')}, ${f('h_t = o_t ⊙ tanh(c_t)')}, ולהשוות זיכרון חיבורי לדריסה ב-${f('RNN')}.`,
            },
          },
          {
            id: 'OBJ-7.1-2',
            text: {
              en: 'Derive the backward pass through the LSTM cell and show how ∂c_t / ∂c_{t−1} = f_t creates the Constant Error Carousel that preserves gradients across hundreds of steps without multiplying by W_hh.',
              he: `לגזור את המעבר לאחור דרך תא ה-${f('LSTM')} ולהראות כיצד ${f('∂c_t / ∂c_{t−1} = f_t')} יוצר את קרוסלת השגיאה הקבועה המשמרת גרדיאנטים לאורך מאות צעדים ללא כפל ב-${f('W_hh')}.`,
            },
          },
          {
            id: 'OBJ-7.1-3',
            text: {
              en: 'Distinguish the full LSTM BPTT gradient from Hochreiter & Schmidhuber’s 1997 cell-only gradient, explaining why the cell-only path satisfies |∏ f_k| ≤ 1 and can fade but never explode.',
              he: `להבחין בין גרדיאנט ${f('BPTT')} מלא ב-${f('LSTM')} לבין גרדיאנט התא-בלבד של הוכרייטר ושמידהובר (1997), ולהסביר מדוע נתיב התא-בלבד מקיים ${f('|∏ f_k| ≤ 1')} ויכול לדעוך אך לעולם לא להתפוצץ.`,
            },
          },
          {
            id: 'OBJ-7.1-4',
            text: {
              en: 'Explain the role of gate-bias initialisation (positive forget bias b_f > 0, negative input bias b_i < 0) and relate memory half-life to the characteristic timescale 1 + e^(b_f).',
              he: `להסביר את תפקיד אתחול הטיות השערים (הטיית שכחה חיובית ${f('b_f > 0')}, הטיית קלט שלילית ${f('b_i < 0')}) ולקשר את אורך הזיכרון לסקאלת הזמן האופיינית ${f('1 + e^(b_f)')}.`,
            },
          },
          {
            id: 'OBJ-7.1-5',
            text: {
              en: 'Compare RNN and LSTM parameter budgets (4× weights per hidden size), long-lag latch performance, and character-level language modelling results at matched parameter counts.',
              he: `להשוות תקציב פרמטרים של ${f('RNN')} מול ${f('LSTM')} (פי 4 משקולות לאותו גודל מצב נסתר), ביצועים במשימת הבריח ארוכת-ההשהיה ותוצאות מודל שפה בתקציב פרמטרים זהה.`,
            },
          },
        ],
      },
    ],
  },
  {
    n: 8,
    part: 'sequences',
    title: { en: 'RNN Regularization', he: 'רגולריזציה ברשתות חוזרות' },
    lessons: [
      {
        id: '8.1',
        title: { en: 'RNN Regularization: dropout on non-recurrent connections only', he: 'רגולריזציה ברשתות חוזרות: Dropout על חיבורים לא-חוזרים בלבד' },
        objectives: [
          {
            id: 'OBJ-8.1-1',
            text: {
              en: 'Explain why applying naive per-step dropout to recurrent hidden-to-hidden connections corrupts memory exponentially over time as (1 − p)^t.',
              he: `להסביר מדוע הפעלת ${f('dropout')} נאיבי בכל צעד על חיבורים חוזרים ממצב למצב משחיתה את הזיכרון באופן מעריכי בזמן כמו ${f('(1 − p)^t')}.`,
            },
          },
          {
            id: 'OBJ-8.1-2',
            text: {
              en: 'Write Zaremba, Sutskever & Vinyals’s (2014) stacked LSTM dropout equations showing that the dropout operator D acts only on vertical non-recurrent inputs h_t^(l−1) while leaving horizontal recurrent paths h_{t−1}^(l) and c_{t−1}^(l) untouched.',
              he: `לכתוב את משוואות ה-${f('dropout')} של זרמבה, סוטסקבר וויניאלס (2014) עבור ${f('LSTM')} מוערם ולהראות שאופרטור ה-${f('D')} פועל רק על קלטים אנכיים לא-חוזרים ${f('h_t^(l−1)')} ומשאיר את המסלולים האופקיים ${f('h_{t−1}^(l)')} ו-${f('c_{t−1}^(l)')} נקיים.`,
            },
          },
          {
            id: 'OBJ-8.1-3',
            text: {
              en: 'Count how many dropout masks an information path crosses in an L-layer stacked RNN over T time steps under naive vs Zaremba dropout (L + T − 1 vs L + 1).',
              he: `לספור כמה מסכות ${f('dropout')} חוצה נתיב מידע ב-${f('RNN')} מוערם בן ${f('L')} שכבות לאורך ${f('T')} צעדי זמן תחת ${f('dropout')} נאיבי מול זרמבה (${f('L + T − 1')} מול ${f('L + 1')}).`,
            },
          },
          {
            id: 'OBJ-8.1-4',
            text: {
              en: 'Compare Zaremba non-recurrent dropout with Gal & Ghahramani’s variational (locked-mask) recurrent dropout, where one mask is sampled per sequence and reused at every time step.',
              he: `להשוות בין ה-${f('dropout')} הלא-חוזר של זרמבה לבין ה-${f('dropout')} הווריאציוני (מסכה נעולה) של גל וגהרמני, שבו דוגמים מסכה אחת לכל רצף וממחזרים אותה בכל צעד זמן.`,
            },
          },
          {
            id: 'OBJ-8.1-5',
            text: {
              en: 'Diagnose train-vs-validation perplexity gaps in deep sequence language models and verify inverted dropout scaling and gradients numerically.',
              he: `לאבחן פערי ${f('perplexity')} בין אימון לאימות במודלי שפה רצפיים עמוקים ולאמת מספרית את סקאלת ה-${f('inverted dropout')} ואת הגרדיאנטים שלה.`,
            },
          },
        ],
      },
    ],
  },
  {
    n: 9,
    part: 'sequences',
    title: { en: 'Seq2Seq', he: 'רצף-לרצף (Seq2Seq)' },
    lessons: [
      {
        id: '9.1',
        title: { en: 'Seq2Seq: encoder–decoder, thought vectors, source reversal, and beam search', he: 'Seq2Seq: מקודד-מפענח, וקטור המחשבה, היפוך מקור וחיפוש אלומה' },
        objectives: [
          {
            id: 'OBJ-9.1-1',
            text: {
              en: 'Write the encoder–decoder Seq2Seq factorisation P(y_1,…,y_{T′} | x_1,…,x_T) = ∏ P(y_t | v, y_{<t}) and explain how a fixed-length thought vector v maps variable-length source sequences to variable-length target sequences.',
              he: `לכתוב את פירוק ההסתברות של מקודד-מפענח ${f('P(y_1,…,y_{T′} | x_1,…,x_T) = ∏ P(y_t | v, y_{<t})')} ולהסביר כיצד וקטור מחשבה באורך קבוע ${f('v')} ממפה רצפי מקור באורך משתנה לרצפי יעד באורך משתנה.`,
            },
          },
          {
            id: 'OBJ-9.1-2',
            text: {
              en: 'Explain the information bottleneck of compressing an entire sentence into a fixed-dimensional vector v ∈ ℝ^H and analyse why translation quality degrades on long sentences.',
              he: `להסביר את צוואר הבקבוק המידעי שבדחיסת משפט שלם לוקטור מממד קבוע ${f('v ∈ ℝ^H')} ולנתח מדוע איכות התרגום יורדת במשפטים ארוכים.`,
            },
          },
          {
            id: 'OBJ-9.1-3',
            text: {
              en: 'Prove that reversing the source sentence in Sutskever, Vinyals & Le (2014) preserves the average source–target distance T while cutting the minimal lag for the first decoded tokens from T down to 1.',
              he: `להוכיח שהיפוך משפט המקור אצל סוטסקבר, ויניאלס ולי (2014) משמר את המרחק הממוצע ${f('T')} בין מקור ליעד תוך קיצוץ ההשהיה המינימלית לאסימונים הראשונים מ-${f('T')} ל-${f('1')}.`,
            },
          },
          {
            id: 'OBJ-9.1-4',
            text: {
              en: 'Contrast teacher forcing during training (conditioning on ground-truth y*_{t−1}) against autoregressive decoding at test time (conditioning on predicted ŷ_{t−1}), and explain exposure bias.',
              he: `להשוות בין ${f('teacher forcing')} באימון (התניה באסימון האמת ${f('y*_{t−1}')}) לבין פענוח אוטורגרסיבי בבדיקה (התניה בחיזוי ${f('ŷ_{t−1}')}), ולהסביר את הטיית החשיפה (${f('exposure bias')}).`,
            },
          },
          {
            id: 'OBJ-9.1-5',
            text: {
              en: 'Execute greedy decoding versus beam search of width B using cumulative log-probabilities and length normalisation, and compare their O(T′V) vs O(BT′V) decoding costs.',
              he: `לבצע פענוח חמדני מול חיפוש אלומה ברוחב ${f('B')} באמצעות סכומי לוג-הסתברויות ונרמול אורך, ולהשוות את עלויות הפענוח ${f('O(T′V)')} מול ${f('O(BT′V)')}.`,
            },
          },
        ],
      },
    ],
  },
  {
    n: 10,
    part: 'sequences',
    title: { en: 'Attention', he: 'מנגנון הקשב (Attention)' },
    lessons: [
      {
        id: '10.1',
        title: { en: 'Attention: dynamic context vectors, soft alignments, and breaking the bottleneck', he: 'מנגנון הקשב: וקטורי הקשר דינמיים, יישור רך ושבירת צוואר הבקבוק' },
        objectives: [
          {
            id: 'OBJ-10.1-1',
            text: {
              en: 'Explain how Bahdanau, Cho & Bengio’s (2014) attention breaks the fixed-vector bottleneck by retaining all T encoder annotations {h_1,…,h_T} and computing a fresh context vector c_i at every decoding step i.',
              he: `להסביר כיצד מנגנון הקשב של בהדנאו, צ'ו ובנג'יו (2014) שובר את צוואר הבקבוק של הוקטור הקבוע באמצעות שמירת כל ${f('T')} מצבי המקודד ${f('{h_1,…,h_T}')} וחישוב וקטור הקשר רענן ${f('c_i')} בכל צעד פענוח ${f('i')}.`,
            },
          },
          {
            id: 'OBJ-10.1-2',
            text: {
              en: 'Write the three-step soft-attention computation — alignment scores e_{ij}, softmax weights α_{ij}, and context vector c_i = ∑_j α_{ij} h_j — and verify ∑_j α_{ij} = 1 and its backward gradients.',
              he: `לכתוב את חישוב הקשב הרך בשלושה שלבים — ציוני יישור ${f('e_{ij}')}, משקלי ${f('softmax')} ${f('α_{ij}')} ווקטור ההקשר ${f('c_i = ∑_j α_{ij} h_j')} — ולאמת ש-${f('∑_j α_{ij} = 1')} ואת הגרדיאנטים במעבר לאחור.`,
            },
          },
          {
            id: 'OBJ-10.1-3',
            text: {
              en: 'Compare Bahdanau’s additive MLP score v_a^⊤ tanh(W_a s_{i−1} + U_a h_j) with Luong’s multiplicative dot-product and bilinear scores, including O(T T′) alignment cost and temperature sharpness.',
              he: `להשוות בין ניקוד הקשב החיבורי של בהדנאו ${f('v_a^⊤ tanh(W_a s_{i−1} + U_a h_j)')} לבין ניקוד מכפלה פנימית ובילינארי של לואונג, כולל עלות יישור ${f('O(T T′)')} וחדות טמפרטורה.`,
            },
          },
          {
            id: 'OBJ-10.1-4',
            text: {
              en: 'Explain why Bahdanau’s encoder uses a bidirectional RNN h_j = [h_j^→; h_j^←] so every annotation summarises both left and right context around source word x_j.',
              he: `להסביר מדוע מקודד בהדנאו משתמש ב-${f('RNN')} דו-כיווני ${f('h_j = [h_j^→; h_j^←]')} כך שכל ייצוג מקודד מסכם גם הקשר משמאל וגם הקשר מימין סביב מילת המקור ${f('x_j')}.`,
            },
          },
          {
            id: 'OBJ-10.1-5',
            text: {
              en: 'Interpret soft alignment heatmaps (including non-monotonic word reordering), contrast differentiable soft attention with non-differentiable hard attention, and explain why attention weights are not automatically causal explanations.',
              he: `לפרש מפות חום של יישור רך (כולל שינוי סדר מילים לא-מונוטוני), להשוות בין קשב רך גזיר לקשב קשיח לא-גזיר, ולהסביר מדוע משקלי קשב אינם בהכרח הסבר סיבתי.`,
            },
          },
        ],
      },
    ],
  },
  {
    n: 11,
    part: 'sequences',
    title: { en: 'Pointer Networks', he: 'רשתות מצביע (Pointer Networks)' },
    lessons: [
      {
        id: '11.1',
        title: { en: 'Pointer Networks: attention as an output pointer over variable-sized inputs', he: 'רשתות מצביע: קשב כמצביע פלט על אוצר מילים באורך משתנה' },
        objectives: [
          {
            id: 'OBJ-11.1-1',
            text: {
              en: 'Explain why a standard Seq2Seq softmax over a fixed dictionary of size V cannot handle problems whose output vocabulary is the set of input indices {1,…,n} varying with every example.',
              he: `להסביר מדוע ${f('softmax')} תקני ב-${f('Seq2Seq')} על מילון קבוע בגודל ${f('V')} אינו יכול לפתור בעיות שאוצר המילים של הפלט שלהן הוא אינדקסי הקלט ${f('{1,…,n}')} המשתנים מדוגמה לדוגמה.`,
            },
          },
          {
            id: 'OBJ-11.1-2',
            text: {
              en: 'Write Vinyals, Fortunato & Jaitly’s (2015) Pointer Network equations u_j^i = v^⊤ tanh(W_1 e_j + W_2 d_i) and P(C_i = j | C_{<i}, P) = softmax(u^i)_j, contrasting pointer probabilities with Bahdanau’s weighted context sum.',
              he: `לכתוב את משוואות רשת המצביע של ויניאלס, פורטונאטו וג'ייטלי (2015) ${f('u_j^i = v^⊤ tanh(W_1 e_j + W_2 d_i)')} ו-${f('P(C_i = j | C_{<i}, P) = softmax(u^i)_j')}, ולהשוות בין הסתברות מצביע לבין וקטור ההקשר המשוקלל של בהדנאו.`,
            },
          },
          {
            id: 'OBJ-11.1-3',
            text: {
              en: 'Explain why a trained Pointer Network generalises zero-shot to input sizes n_test ≠ n_train with zero architectural change, and apply logit masking (−∞) to enforce valid permutations.',
              he: `להסביר מדוע רשת מצביע מאומנת מכלילה ללא שינוי ארכיטקטוני לגדלי קלט חדשים ${f('n_test ≠ n_train')}, וליישם מיסוך לוגיטים (${f('−∞')}) לאכיפת תמורות חוקיות.`,
            },
          },
          {
            id: 'OBJ-11.1-4',
            text: {
              en: 'Formulate geometric combinatorial problems (2D convex hull, Delaunay triangulation, and the Travelling Salesperson Problem) as pointer sequences over an input point set P = {P_1,…,P_n}.',
              he: `לנסח בעיות קומבינטוריות גאומטריות (קמור דו-ממדי, טריאנגולציית דלוניי ובעיית הסוכן הנוסע) כרצפי מצביעים על קבוצת נקודות קלט ${f('P = {P_1,…,P_n}')}.`,
            },
          },
          {
            id: 'OBJ-11.1-5',
            text: {
              en: 'Evaluate Pointer Network strengths and limits on combinatorial optimisation, distinguishing approximate neural heuristics from exact NP-hard solvers.',
              he: `להעריך את החוזקות והמגבלות של רשתות מצביע באופטימיזציה קומבינטורית, ולהבחין בין היוריסטיקות נוירוניות מקורבות לבין פותרים מדויקים של בעיות ${f('NP')}-קשות.`,
            },
          },
        ],
      },
    ],
  },
  {
    n: 12,
    part: 'sequences',
    title: { en: 'Order Matters: Seq2Seq for Sets', he: 'סדר משנה: Seq2Seq לקבוצות' },
    lessons: [
      {
        id: '12.1',
        title: { en: 'Order Matters: permutation-invariant Read–Process–Write and output ordering for sets', he: 'סדר משנה: Read–Process–Write אדיש-לתמורה וסדר פלט לקבוצות' },
        objectives: [
          {
            id: 'OBJ-12.1-1',
            text: {
              en: 'Define permutation invariance f(π(X)) = f(X) and permutation equivariance f(π(X)) = π(f(X)), and prove why a standard RNN encoder violates permutation invariance on unordered sets.',
              he: `להגדיר אדישות לתמורה ${f('f(π(X)) = f(X)')} ושוויון לתמורה ${f('f(π(X)) = π(f(X))')}, ולהוכיח מדוע מקודד ${f('RNN')} רגיל מפר אדישות לתמורה על קבוצות לא-סדורות.`,
            },
          },
          {
            id: 'OBJ-12.1-2',
            text: {
              en: 'Write Vinyals, Bengio & Kudlur’s (2015) Read–Process–Write (Set2Set) equations over content-addressable memory and prove that the Process state q_P* is strictly permutation-invariant for every step count P ≥ 1.',
              he: `לכתוב את משוואות ${f('Read–Process–Write')} (${f('Set2Set')}) של ויניאלס, בנג'יו וקודלור (2015) על זיכרון נגיש-לפי-תוכן ולהוכיח שמצב העיבוד ${f('q_P*')} אדיש לחלוטין לתמורות לכל ${f('P ≥ 1')}.`,
            },
          },
          {
            id: 'OBJ-12.1-3',
            text: {
              en: 'Explain why running multiple iterative attention Process steps (P > 1) is strictly more expressive than single-pass sum/mean pooling (DeepSets / P = 0) on relational tasks such as sorting.',
              he: `להסביר מדוע הרצת מספר צעדי עיבוד איטרטיביים עם קשב (${f('P > 1')}) מביעה יותר מאשר איגום סכום/ממוצע במעבר אחד (${f('DeepSets / P = 0')}) במשימות יחסיות כמו מיון.`,
            },
          },
          {
            id: 'OBJ-12.1-4',
            text: {
              en: 'Explain why choosing a canonical output ordering matters dramatically when decoding an unordered target set autoregressively (Vinyals et al.’s “Order Matters” finding).',
              he: `להסביר מדוע בחירת סדר פלט קנוני משפיעה דרמטית בעת פענוח אוטורגרסיבי של קבוצת יעד לא-סדורה (ממצא “Order Matters” של ויניאלס ועמיתיו).`,
            },
          },
          {
            id: 'OBJ-12.1-5',
            text: {
              en: 'Compare DeepSets, Read–Process–Write (Set2Set), and positional-encoding-free Transformer self-attention on invariance/equivariance guarantees and computational scaling.',
              he: `להשוות בין ${f('DeepSets')}, ${f('Read–Process–Write (Set2Set)')} ובין קשב עצמי בטרנספורמר ללא קידוד מיקום מבחינת הבטחות אדישות/שוויון לתמורה וסקאלת חישוב.`,
            },
          },
        ],
      },
    ],
  },
  {
    n: 13,
    part: 'transformers',
    title: { en: 'The Transformer', he: 'הטרנספורמר' },
    lessons: [
      {
        id: '13.1',
        title: {
          en: 'The Transformer: scaled dot-product self-attention, multi-head projections, and positional encoding',
          he: 'הטרנספורמר: קשב עצמי מנומל-ממד, ריבוי ראשים וקידוד מיקום',
        },
        objectives: [
          {
            id: 'OBJ-13.1-1',
            text: {
              en: 'Write Vaswani et al.’s (2017) scaled dot-product self-attention Attention(Q,K,V) = softmax(Q K^⊤ / √d_k) V and prove why dividing by √d_k prevents dot-product variance from growing as d_k and saturating softmax.',
              he: `לכתוב את קשב המכפלה הפנימית המנומל של ווסוואני ועמיתיו (2017) ${f('Attention(Q,K,V) = softmax(Q K^⊤ / √d_k) V')} ולהוכיח מדוע החלוקה ב-${f('√d_k')} מונעת מהשונות לצמוח כ-${f('d_k')} ומרוויית ה-${f('softmax')}.`,
            },
          },
          {
            id: 'OBJ-13.1-2',
            text: {
              en: 'Explain how Multi-Head Attention projects Q, K, V into h parallel subspaces of dimension d_k = d_model / h, computes attention independently per head, and concatenates outputs at roughly the same compute cost as a single full-width head.',
              he: `להסביר כיצד קשב רב-ראשים מטיל את ${f('Q, K, V')} אל ${f('h')} תת-מרחבים מקבילים בממד ${f('d_k = d_model / h')}, מחשב קשב בנפרד בכל ראש ומחבר אותם בעלות חישוב דומה לראש יחיד רחב.`,
            },
          },
          {
            id: 'OBJ-13.1-3',
            text: {
              en: 'Explain why pure self-attention is permutation-equivariant and derive how sinusoidal positional encodings PE(pos, 2i) = sin(pos / 10000^(2i/d_model)) inject absolute and relative token order.',
              he: `להסביר מדוע קשב עצמי טהור הוא שווה-תמורה ולגזור כיצד קידודי מיקום סינוסואידליים ${f('PE(pos, 2i) = sin(pos / 10000^(2i/d_model))')} מזריקים סדר מוחלט ויחסי של אסימונים.`,
            },
          },
          {
            id: 'OBJ-13.1-4',
            text: {
              en: 'Explain the role of the upper-triangular causal mask (−∞ before softmax) in autoregressive decoder self-attention, and contrast Layer Normalization (across features per token) with Batch Normalization (across batch).',
              he: `להסביר את תפקיד המסכה הסיבתית המשולשת העליונה (${f('−∞')} לפני ${f('softmax')}) בקשב עצמי אוטורגרסיבי במפענח, ולהשוות בין נרמול שכבה (על מאפיינים לכל אסימון) לבין נרמול אצווה.`,
            },
          },
          {
            id: 'OBJ-13.1-5',
            text: {
              en: 'Compare Transformer self-attention against RNNs and convolutions on maximum path length O(1) vs O(n), parallelizability across sequence positions, and O(n² d) vs O(n d²) complexity.',
              he: `להשוות בין קשב עצמי בטרנספורמר לבין ${f('RNN')} וקונבולוציה מבחינת אורך נתיב מרבי ${f('O(1)')} מול ${f('O(n)')}, מקביליות על פני מיקומים, וסיבוכיות ${f('O(n² d)')} מול ${f('O(n d²)')}.`,
            },
          },
        ],
      },
    ],
  },
  {
    n: 14,
    part: 'transformers',
    title: { en: 'Scaling Laws', he: 'חוקי קנה מידה' },
    lessons: [
      {
        id: '14.1',
        title: {
          en: 'Scaling Laws: power-law loss, compute-optimal allocation, and Kaplan vs Chinchilla',
          he: 'חוקי קנה מידה: הפסד כחוק חזקה, הקצאה מיטבית לחישוב וקפלן מול צ׳ינצ׳ילה',
        },
        objectives: [
          {
            id: 'OBJ-14.1-1',
            text: {
              en: 'Explain empirical neural scaling laws L(N, D) = E + A N^(−α) + B D^(−β), interpret power-law straight lines on log–log axes, and explain the irreducible entropy floor E.',
              he: `להסביר חוקי קנה מידה אמפיריים ${f('L(N, D) = E + A N^(−α) + B D^(−β)')}, לפרש קווים ישרים של חוק חזקה בצירים לוגריתמיים ולהסביר את רצפת האנטרופיה הבלתי-פריקה ${f('E')}.`,
            },
          },
          {
            id: 'OBJ-14.1-2',
            text: {
              en: 'Derive the standard Transformer training compute estimate C ≈ 6 N D FLOPs (2 N per token forward, 4 N backward) and distinguish model parameters N, training tokens D, and total compute budget C.',
              he: `לגזור את אומדן החישוב הסטנדרטי לאימון טרנספורמר ${f('C ≈ 6 N D')} FLOPs (${f('2 N')} קדימה ו-${f('4 N')} לאחור לאסימון) ולהבחין בין מספר פרמטרים ${f('N')}, אסימוני אימון ${f('D')} ותקציב חישוב ${f('C')}.`,
            },
          },
          {
            id: 'OBJ-14.1-3',
            text: {
              en: 'Use Lagrange multipliers to minimize L(N, D) = E + A N^(−α) + B D^(−β) subject to C = 6 N D, obtaining compute-optimal exponents N_opt ∝ C^a and D_opt ∝ C^b with a = β/(α+β) and b = α/(α+β).',
              he: `להשתמש בכופלי לגראנז׳ כדי למזער ${f('L(N, D) = E + A N^(−α) + B D^(−β)')} תחת האילוץ ${f('C = 6 N D')}, ולקבל את מעריכי הקצאת החישוב המיטבית ${f('N_opt ∝ C^a')} ו-${f('D_opt ∝ C^b')} עם ${f('a = β/(α+β)')} ו-${f('b = α/(α+β)')}.`,
            },
          },
          {
            id: 'OBJ-14.1-4',
            text: {
              en: 'Contrast Kaplan et al. (2020) (N ∝ C^0.73, D ∝ C^0.27 — favoring huge undertrained models) against Hoffmann et al. (2022) Chinchilla (N ∝ C^0.5, D ∝ C^0.5, D ≈ 20 N), and explain how the learning-rate schedule can affect the comparison.',
              he: `להשוות בין קפלן ועמיתיו (2020) (${f('N ∝ C^0.73, D ∝ C^0.27')} — העדפת מודלים ענקיים בתת-אימון) לבין הופמן ועמיתיו (2022) צ׳ינצ׳ילה (${f('N ∝ C^0.5, D ∝ C^0.5, D ≈ 20 N')}), ולהסביר כיצד אופק דעיכת קצב הלמידה עשוי להשפיע על ההשוואה.`,
            },
          },
          {
            id: 'OBJ-14.1-5',
            text: {
              en: 'Analyze practical trade-offs beyond training-compute optimality: inference-optimal overtraining (D ≫ 20 N), data bottlenecks, and why scaling laws predict smooth cross-entropy loss across orders of magnitude.',
              he: `לנתח שיקולי פשרה מעשיים מעבר לאופטימליות חישוב באימון: אימון-יתר מיטבי להסקה (${f('D ≫ 20 N')}), צווארי בקבוק של נתונים ומדוע חוקי קנה מידה חוזים ירידה חלקה באנטרופיה הצולבת על פני סדרי גודל.`,
            },
          },
        ],
      },
    ],
  },
  {
    n: 15,
    part: 'transformers',
    title: { en: 'GPipe & Pipeline Parallelism', he: 'GPipe ומקביליות צינור' },
    lessons: [
      {
        id: '15.1',
        title: {
          en: 'GPipe: micro-batch pipeline parallelism, the bubble fraction, and activation recomputation',
          he: 'GPipe: מקביליות צינור במיקרו-אצוות, שבר הבועה וחישוב מחדש של אקטיבציות',
        },
        objectives: [
          {
            id: 'OBJ-15.1-1',
            text: {
              en: 'Explain why giant models outgrow single-accelerator memory and why naive layer-wise model parallelism leaves (K − 1)/K of all K devices idle at every instant.',
              he: `להסביר מדוע מודלי ענק חורגים מזיכרון של מאיץ יחיד ומדוע מקביליות מודל נאיבית לפי שכבות משאירה חלק של ${f('(K − 1)/K')} מתוך ${f('K')} המאיצים בטלים בכל רגע.`,
            },
          },
          {
            id: 'OBJ-15.1-2',
            text: {
              en: 'Construct Huang et al.’s (2018) GPipe micro-batch pipeline schedule for K stages and M micro-batches, and derive the exact pipeline bubble fraction O_bubble = (K − 1)/(M + K − 1) and hardware utilization U = M/(M + K − 1).',
              he: `לבנות את לוח הזמנים של צינור המיקרו-אצוות ב-${f('GPipe')} (הואנג ועמיתיו, 2018) עבור ${f('K')} שלבים ו-${f('M')} מיקרו-אצוות, ולגזור את שבר הבועה המדויק ${f('O_bubble = (K − 1)/(M + K − 1)')} ואת הניצולת ${f('U = M/(M + K − 1)')}.`,
            },
          },
          {
            id: 'OBJ-15.1-3',
            text: {
              en: 'Prove why synchronous gradient accumulation over M micro-batches of size N/M produces gradients mathematically identical to a single full mini-batch of size N (for layers without cross-example coupling such as LayerNorm).',
              he: `להוכיח מדוע צבירת גרדיאנטים סינכרונית על פני ${f('M')} מיקרו-אצוות בגודל ${f('N/M')} מפיקה גרדיאנטים זהים מתמטית למיני-אצווה מלאה בגודל ${f('N')} (לשכבות ללא צימוד בין דוגמאות כמו ${f('LayerNorm')}).`,
            },
          },
          {
            id: 'OBJ-15.1-4',
            text: {
              en: 'Derive the peak activation memory reduction of activation recomputation (rematerialization) in GPipe from O(N L / K) down to O(N + (L/K)(N/M)) per stage, and quantify its ~33% FLOP overhead (6 N D → 8 N D).',
              he: `לגזור את צמצום שיא זיכרון האקטיבציות באמצעות חישוב מחדש (rematerialization) ב-${f('GPipe')} מ-${f('O(N L / K)')} אל ${f('O(N + (L/K)(N/M))')} לשלב, ולכמת את תקורת החישוב של כ-${f('33%')} (${f('6 N D → 8 N D')}).`,
            },
          },
          {
            id: 'OBJ-15.1-5',
            text: {
              en: 'Compare data parallelism, tensor/intra-layer parallelism, GPipe synchronous pipeline parallelism, and 1F1B schedules on memory footprint, communication volume, and bubble overhead.',
              he: `להשוות בין מקביליות נתונים, מקביליות טנסורים, מקביליות צינור סינכרונית (${f('GPipe')}) ותזמון ${f('1F1B')} מבחינת צריכת זיכרון, נפח תקשורת ותקורת הבועה.`,
            },
          },
        ],
      },
    ],
  },
  {
    n: 16,
    part: 'generative',
    title: { en: 'VAE → Variational Lossy Autoencoder', he: 'מקודד אוטומטי וריאציוני (VAE → VLAE)' },
    lessons: [
      {
        id: '16.1',
        title: {
          en: 'VAE → Variational Lossy Autoencoder: ELBO, the reparameterization trick, posterior collapse, and bits-back coding',
          he: 'VAE ← מקודד אוטומטי וריאציוני מאבד-מידע: ELBO, טריק הפרמטריזציה מחדש, קריסת פוסטריור וקידוד bits-back',
        },
        objectives: [
          {
            id: 'OBJ-16.1-1',
            text: {
              en: 'Explain why a deterministic autoencoder cannot sample novel data cleanly (holes in latent space) and why computing the exact marginal likelihood p_θ(x) = ∫ p_θ(x|z) p(z) dz in a latent-variable model is intractable.',
              he: `להסביר מדוע מקודד אוטומטי דטרמיניסטי אינו יכול לדגום נתונים חדשים בצורה חלקה (חורים במרחב החבוי) ומדוע חישוב הנראות השולית המדויקת ${f('p_θ(x) = ∫ p_θ(x|z) p(z) dz')} במודל משתנים חבויים אינו ישים.`,
            },
          },
          {
            id: 'OBJ-16.1-2',
            text: {
              en: 'Derive the Evidence Lower Bound (ELBO) log p_θ(x) = L_ELBO(x) + D_KL(q_φ(z|x) ‖ p_θ(z|x)) ≥ E_q[log p_θ(x|z)] − D_KL(q_φ(z|x) ‖ p(z)), and compute the closed-form Gaussian KL divergence −(1/2) ∑_j (1 + log σ_j² − μ_j² − σ_j²).',
              he: `לגזור את החסם התחתון לראיה (ELBO) ${f('log p_θ(x) = L_ELBO(x) + D_KL(q_φ(z|x) ‖ p_θ(z|x)) ≥ E_q[log p_θ(x|z)] − D_KL(q_φ(z|x) ‖ p(z))')}, ולחשב את סטיית KL הגאוסית הסגורה ${f('−(1/2) ∑_j (1 + log σ_j² − μ_j² − σ_j²)')}.`,
            },
          },
          {
            id: 'OBJ-16.1-3',
            text: {
              en: 'Explain why direct sampling z ~ N(μ_φ(x), σ_φ²(x)) blocks backpropagation into φ, and derive Kingma & Welling’s (2013) reparameterization trick z = μ + σ ⊙ ε (ε ~ N(0, I)) enabling low-variance gradients ∂z/∂μ = 1 and ∂z/∂σ = ε.',
              he: `להסביר מדוע דגימה ישירה ${f('z ~ N(μ_φ(x), σ_φ²(x))')} חוסמת פעפוע לאחור אל ${f('φ')}, ולגזור את טריק הפרמטריזציה מחדש של קינגמה וולינג (2013) ${f('z = μ + σ ⊙ ε')} (${f('ε ~ N(0, I)')}) המאפשר גרדיאנטים ${f('∂z/∂μ = 1')} ו-${f('∂z/∂σ = ε')}.`,
            },
          },
          {
            id: 'OBJ-16.1-4',
            text: {
              en: 'Diagnose posterior collapse (q_φ(z|x) ≈ p(z), D_KL → 0) when pairing a VAE with a powerful autoregressive decoder (PixelCNN / Transformer) that can model p(x) without using z.',
              he: `לאבחן קריסת פוסטריור (${f('q_φ(z|x) ≈ p(z)')}, ${f('D_KL → 0')}) כאשר מצמידים ${f('VAE')} למפענח אוטורגרסיבי חזק (${f('PixelCNN / Transformer')}) המסוגל למדל את ${f('p(x)')} בלי להשתמש ב-${f('z')}.`,
            },
          },
          {
            id: 'OBJ-16.1-5',
            text: {
              en: 'Explain Chen et al.’s (2016) Variational Lossy Autoencoder (VLAE) bits-back perspective: intentionally restricting the autoregressive decoder’s receptive field forces local texture into the decoder while preserving global structure in the lossy latent code z.',
              he: `להסביר את נקודת המבט של ${f('Variational Lossy Autoencoder (VLAE)')} (צ׳ן ועמיתיו, 2016) וקידוד ${f('bits-back')}: הגבלה מכוונת של שדה הקליטה של המפענח האוטורגרסיבי מכריחה מרקם מקומי להישאר במפענח ומבנה גלובלי להישמר בקוד החבוי המאבד-מידע ${f('z')}.`,
            },
          },
        ],
      },
    ],
  },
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
