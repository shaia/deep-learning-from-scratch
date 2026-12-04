/**
 * Live figure 10.1a: Bahdanau & Luong Soft Alignment Matrix Heatmap.
 * Shows target tokens (rows i) attending over all bidirectional source annotations (columns j)
 * with explicit numeric weights alpha_{ij} inside cells (accessible: never colour-only!),
 * highlighted active decoder step i, temperature sharpness control, and live sum/peak/entropy readouts.
 */

import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import {
  attentionEntropy,
  buildAlignmentDemo,
  type AlignmentPreset,
  type AttentionScorer,
} from '~/dl/attention';
import type { Lang } from '~/i18n';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { useFigureCanvas } from './core/canvas';
import { withAlpha } from './core/ink';
import SimShell, { Slider, Toggle, type TaskDef } from './core/SimShell';

export interface AttentionMatrixProps {
  id: string;
  lang: Lang;
  preset?: AlignmentPreset;
  scorer?: AttentionScorer;
  step?: number;
  temp?: number;
  tasks?: string[];
}

const COPY = {
  en: {
    aria: 'Soft attention alignment matrix heatmap between English source words and French target words',
    presets: { reorder: 'European Economic Area', monotonic: 'The cat sat on the warm mat' } as Record<AlignmentPreset, string>,
    scorers: { additive: 'Bahdanau (additive)', dot: 'Luong (dot)' } as Record<AttentionScorer, string>,
    sliders: { step: 'Decoder step i', temp: 'Temperature τ' },
    readout: { sum: '∑ αᵢⱼ', peak: 'Peak alignment', entropy: 'Entropy H(αᵢ)' },
    tasks: {
      'inspect-reorder': 'Select "European Economic Area" and step i = 5 ("zone") to see it attend to "Area" (col 7).',
      'sharp-temp': 'Lower temperature τ ≤ 0.4 and watch soft attention sharpen toward hard argmax (H → 0).',
      'diffuse-temp': 'Raise temperature τ ≥ 3.5 and watch weights flatten toward uniform 1/T mean pooling.',
    } as Record<string, string>,
  },
  he: {
    aria: 'מפת חום של מטריצת יישור בקשב רך בין מילות מקור באנגלית למילות יעד בצרפתית',
    presets: { reorder: 'European Economic Area', monotonic: 'The cat sat on the warm mat' } as Record<AlignmentPreset, string>,
    scorers: { additive: 'בהדנאו (חיבורי)', dot: 'לואונג (מכפלה)' } as Record<AttentionScorer, string>,
    sliders: { step: 'צעד מפענח ⁦i⁩', temp: 'טמפרטורה ⁦τ⁩' },
    readout: { sum: '⁦∑ αᵢⱼ⁩', peak: 'יישור שיא', entropy: 'אנטרופיה ⁦H(αᵢ)⁩' },
    tasks: {
      'inspect-reorder': 'בחרו ב-"European Economic Area" ובצעד ⁦i = 5⁩ ("zone") וראו את המיקוד ב-"Area" (עמודה 7).',
      'sharp-temp': 'הנמיכו טמפרטורה ל-⁦τ ≤ 0.4⁩ וראו כיצד קשב רך מתחדד לקשב קשיח (⁦H → 0⁩).',
      'diffuse-temp': 'העלו טמפרטורה ל-⁦τ ≥ 3.5⁩ וראו את המשקלים מתיישרים לממוצע אחיד ⁦1/T⁩.',
    } as Record<string, string>,
  },
};

export default function AttentionMatrix(props: AttentionMatrixProps) {
  const t = COPY[props.lang];
  const initPreset: AlignmentPreset = props.preset ?? 'reorder';
  const initScorer: AttentionScorer = props.scorer ?? 'additive';
  const initStep = props.step ?? 4; // 0-based index -> 5th target word "zone"
  const initTemp = props.temp ?? 1.0;

  const [preset, setPreset] = useState<AlignmentPreset>(initPreset);
  const [scorer, setScorer] = useState<AttentionScorer>(initScorer);
  const [step, setStep] = useState(initStep);
  const [temp, setTemp] = useState(initTemp);

  const demo = useMemo(() => buildAlignmentDemo(preset, scorer, temp), [preset, scorer, temp]);
  const activeRow = Math.max(0, Math.min(demo.tgt.length - 1, step));
  const rowWeights = demo.weights[activeRow];
  const sumW = rowWeights.reduce((a, b) => a + b, 0);
  const peakJ = rowWeights.indexOf(Math.max(...rowWeights));
  const ent = attentionEntropy(rowWeights);

  const ref = useRef({ demo, activeRow });
  ref.current = { demo, activeRow };

  const { canvasRef, invalidate } = useFigureCanvas(
    ({ ctx, view, palette }) => {
      const { demo: d, activeRow: rowIdx } = ref.current;
      ctx.fillStyle = palette.paper;
      ctx.fillRect(0, 0, view.w, view.h);

      const nRows = d.tgt.length;
      const nCols = d.src.length;
      const leftPad = 76;
      const topPad = 48;
      const rightPad = 14;
      const botPad = 16;

      const gridW = view.w - leftPad - rightPad;
      const gridH = view.h - topPad - botPad;
      const cw = gridW / nCols;
      const ch = gridH / nRows;

      // Column headers (source words, slightly tilted or compact)
      ctx.fillStyle = palette.ink;
      ctx.font = `600 10px ${palette.fontUi}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      for (let j = 0; j < nCols; j++) {
        const cx = leftPad + (j + 0.5) * cw;
        const word = d.src[j].length > 8 ? d.src[j].slice(0, 7) + '…' : d.src[j];
        ctx.fillText(word, cx, topPad - 8);
      }

      // Row headers (target words) + heatmap cells with explicit numeric weight text
      for (let i = 0; i < nRows; i++) {
        const ry = topPad + i * ch;
        const isCurrent = i === rowIdx;

        ctx.fillStyle = isCurrent ? palette.hot : palette.ink;
        ctx.font = `${isCurrent ? 700 : 500} 10.5px ${palette.fontUi}`;
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(d.tgt[i], leftPad - 8, ry + ch / 2);

        for (let j = 0; j < nCols; j++) {
          const w = d.weights[i][j];
          const cx = leftPad + j * cw;
          ctx.fillStyle = withAlpha(isCurrent ? palette.hot : palette.cold, 0.08 + 0.82 * w);
          ctx.fillRect(cx + 1, ry + 1, cw - 2, ch - 2);

          // Border around cell (bold for active row)
          ctx.strokeStyle = isCurrent ? palette.hot : palette.rule;
          ctx.lineWidth = isCurrent ? 1.6 : 0.8;
          ctx.strokeRect(cx + 1, ry + 1, cw - 2, ch - 2);

          // Explicit numeric percentage inside every cell (accessibility: never colour-only!)
          ctx.fillStyle = w > 0.55 ? palette.paper : palette.ink;
          ctx.font = `${w > 0.35 ? 700 : 500} 9.5px ${palette.fontUi}`;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(w.toFixed(2), cx + cw / 2, ry + ch / 2);
        }
      }
    },
    { worldWidth: 10, worldHeight: 8, animate: false },
  );

  useEffect(() => {
    invalidate();
  }, [preset, scorer, step, temp, invalidate]);

  useEffect(
    () =>
      subscribeSteps(props.id, (st) => {
        if (st.preset === 'reorder' || st.preset === 'monotonic') setPreset(st.preset);
        if (st.scorer === 'additive' || st.scorer === 'dot') setScorer(st.scorer);
        if (typeof st.step === 'number') setStep(st.step);
        if (typeof st.temp === 'number') setTemp(st.temp);
      }),
    [props.id],
  );

  useEffect(() => {
    if (preset === 'reorder' && activeRow === 4) markTask(`${props.id}:inspect-reorder`);
    if (temp <= 0.4) markTask(`${props.id}:sharp-temp`);
    if (temp >= 3.5) markTask(`${props.id}:diffuse-temp`);
  }, [preset, activeRow, temp, props.id]);

  const reset = () => {
    setPreset(initPreset);
    setScorer(initScorer);
    setStep(initStep);
    setTemp(initTemp);
  };

  const taskDefs: TaskDef[] = (props.tasks ?? [])
    .filter((id) => id in t.tasks)
    .map((id) => ({ id, label: t.tasks[id] }));

  return (
    <SimShell
      fig={props.id}
      lang={props.lang}
      label={t.aria}
      canvasRef={canvasRef}
      aspect={1.18}
      onReset={reset}
      tasks={taskDefs}
      live={`step ${activeRow + 1} (${demo.tgt[activeRow]}) -> ${demo.src[peakJ]} (${(rowWeights[peakJ] * 100).toFixed(0)}%), entropy ${ent.toFixed(2)}`}
      readout={
        <div class="sim-stats">
          <div class="stat">
            <span>{t.readout.sum}</span>
            <strong class="q" data-testid="att-sum">
              {sumW.toFixed(2)}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.peak}</span>
            <strong class="q" data-testid="att-peak">
              {demo.src[peakJ]} ({(rowWeights[peakJ] * 100).toFixed(0)}%)
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.entropy}</span>
            <strong class="q" data-testid="att-entropy">
              {ent.toFixed(2)}
            </strong>
          </div>
        </div>
      }
      controls={
        <>
          <div class="sim-row">
            {(['reorder', 'monotonic'] as AlignmentPreset[]).map((p) => (
              <Toggle key={p} label={t.presets[p]} on={preset === p} onChange={() => setPreset(p)} />
            ))}
          </div>
          <div class="sim-row">
            {(['additive', 'dot'] as AttentionScorer[]).map((s) => (
              <Toggle key={s} label={t.scorers[s]} on={scorer === s} onChange={() => setScorer(s)} />
            ))}
          </div>
          <Slider
            label={t.sliders.step}
            value={activeRow + 1}
            min={1}
            max={demo.tgt.length}
            step={1}
            format={(v) => `${v} (${demo.tgt[v - 1]})`}
            onChange={(v) => setStep(v - 1)}
          />
          <Slider
            label={t.sliders.temp}
            value={temp}
            min={0.2}
            max={4.5}
            step={0.1}
            format={(v) => v.toFixed(1)}
            onChange={setTemp}
          />
        </>
      }
    />
  );
}
