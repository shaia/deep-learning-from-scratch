/**
 * Live figure 12.1a: Permutation-Invariant Read–Process–Write (Set2Set) vs Sequential RNN.
 * Top: the exact same 6-element set presented in Original order vs Shuffled order π(X),
 * showing equivariant content-addressable attention weights following each item as it moves.
 * Bottom: side-by-side 4-coordinate encoded representation bars comparing Original vs Shuffled
 * (exact 0.0000 drift under Set2Set vs large broken drift under Sequential RNN).
 */

import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import {
  applyPermutation,
  compareInvariance,
  DEFAULT_SET,
  DEMO_PERMUTATION,
  type SetEncoderMode,
} from '~/dl/setSeq2Seq';
import type { Lang } from '~/i18n';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { useFigureCanvas } from './core/canvas';
import { withAlpha } from './core/ink';
import SimShell, { Slider, Toggle, type TaskDef } from './core/SimShell';

export interface SetProcessBlockProps {
  id: string;
  lang: Lang;
  encoder?: SetEncoderMode;
  shuffled?: boolean;
  processSteps?: number;
  tasks?: string[];
}

const COPY = {
  en: {
    aria: 'Comparison of permutation-invariant Read-Process-Write set encoder against an order-sensitive sequential RNN',
    modes: { set2set: 'Read–Process–Write (Set2Set)', rnn: 'Sequential RNN' } as Record<SetEncoderMode, string>,
    shuffleLabel: 'Shuffle input π(X)',
    sliders: { steps: 'Process steps P' },
    readout: { drift: 'State drift ‖f(πX)−f(X)‖', steps: 'Process steps P', invariant: 'Invariant?' },
    yes: 'YES (0.000)',
    no: 'NO (order-dependent)',
    labels: { orig: 'Original X', shuf: 'Shuffled π(X)', state: 'Encoded set state (Original vs π(X))' },
    tasks: {
      'shuffle-rnn': 'Switch to Sequential RNN with Shuffle π(X) on and observe the huge non-zero state drift.',
      'shuffle-set2set': 'Switch to Read–Process–Write (Set2Set) and confirm drift drops to exact 0.000.',
      'multi-step': 'Increase Process steps P ≥ 4 to refine iterative attention over content-addressable memory.',
    } as Record<string, string>,
  },
  he: {
    aria: 'השוואה בין מקודד קבוצות אדיש-לתמורה Read-Process-Write לבין RNN סדרתי רגיש-לסדר',
    modes: { set2set: 'Read–Process–Write (Set2Set)', rnn: 'RNN סדרתי' } as Record<SetEncoderMode, string>,
    shuffleLabel: 'ערבוב קלט ⁦π(X)⁩',
    sliders: { steps: 'צעדי עיבוד ⁦P⁩' },
    readout: { drift: 'סחף מצב ⁦‖f(πX)−f(X)‖⁩', steps: 'צעדי עיבוד ⁦P⁩', invariant: 'אדיש לתמורה?' },
    yes: 'כן (⁦0.000⁩)',
    no: 'לא (תלוי-סדר)',
    labels: { orig: 'מקורי X', shuf: 'מעורבב π(X)', state: 'מצב הקבוצה המקודד (מקורי מול π(X))' },
    tasks: {
      'shuffle-rnn': 'עברו ל-RNN סדרתי עם ערבוב ⁦π(X)⁩ מופעל וראו את סחף המצב הגדול.',
      'shuffle-set2set': 'עברו ל-Read–Process–Write (Set2Set) וודאו שהסחף צונח ל-⁦0.000⁩ מדויק.',
      'multi-step': 'הגדילו את צעדי העיבוד ל-⁦P ≥ 4⁩ כדי לחדד קשב איטרטיבי על הזיכרון הנגיש-לפי-תוכן.',
    } as Record<string, string>,
  },
};

export default function SetProcessBlock(props: SetProcessBlockProps) {
  const t = COPY[props.lang];
  const initEnc: SetEncoderMode = props.encoder ?? 'set2set';
  const initShuf = props.shuffled ?? true;
  const initP = props.processSteps ?? 3;

  const [encoder, setEncoder] = useState<SetEncoderMode>(initEnc);
  const [shuffled, setShuffled] = useState(initShuf);
  const [processSteps, setProcessSteps] = useState(initP);

  const cmp = useMemo(
    () => compareInvariance(DEFAULT_SET, DEMO_PERMUTATION, encoder, processSteps),
    [encoder, processSteps],
  );
  const displayItems = useMemo(
    () => (shuffled ? applyPermutation(DEFAULT_SET, DEMO_PERMUTATION) : DEFAULT_SET),
    [shuffled],
  );
  const displayWeights = shuffled ? cmp.permWeights : cmp.origWeights;

  const ref = useRef({ encoder, shuffled, processSteps, cmp, displayItems, displayWeights, labels: t.labels });
  ref.current = { encoder, shuffled, processSteps, cmp, displayItems, displayWeights, labels: t.labels };

  const { canvasRef, invalidate } = useFigureCanvas(
    ({ ctx, view, palette }) => {
      const { encoder: enc, shuffled: shuf, cmp: c, displayItems: items, displayWeights: weights, labels } = ref.current;
      ctx.fillStyle = palette.paper;
      ctx.fillRect(0, 0, view.w, view.h);

      const padX = 24;
      const topH = Math.round(view.h * 0.48);

      // Top panel: input set cards in current order + attention weight bar beneath each card
      ctx.fillStyle = palette.ink;
      ctx.font = `700 11px ${palette.fontUi}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(shuf ? labels.shuf : labels.orig, padX, 12);

      const n = items.length;
      const cardGap = 8;
      const cardW = (view.w - 2 * padX - (n - 1) * cardGap) / n;
      const cardY = 34;
      const cardH = Math.max(46, topH - 66);

      items.forEach((item, i) => {
        const x = padX + i * (cardW + cardGap);
        const w = weights[i];
        const accent = enc === 'set2set' ? palette.work : palette.hot;

        ctx.fillStyle = withAlpha(accent, 0.08 + 0.45 * w);
        ctx.strokeStyle = accent;
        ctx.lineWidth = w > 0.2 ? 2.2 : 1.2;
        ctx.beginPath();
        ctx.roundRect(x, cardY, cardW, cardH, 6);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = palette.ink;
        ctx.font = `700 12px ${palette.fontUi}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(item.id, x + cardW / 2, cardY + cardH * 0.34);

        ctx.fillStyle = palette.ink2;
        ctx.font = `500 10px ${palette.fontUi}`;
        ctx.fillText(item.value.toFixed(2), x + cardW / 2, cardY + cardH * 0.68);

        // Attention/recency weight label below card
        ctx.fillStyle = accent;
        ctx.font = `700 9.5px ${palette.fontUi}`;
        ctx.fillText(`α=${w.toFixed(2)}`, x + cardW / 2, cardY + cardH + 12);
      });

      // Bottom panel: side-by-side 4-coordinate state comparison (Original X vs Shuffled π(X))
      const botTop = topH + 20;
      const botBottom = view.h - 24;
      const botH = Math.max(50, botBottom - botTop);
      const midY = botTop + botH / 2;

      ctx.fillStyle = palette.ink;
      ctx.font = `600 10.5px ${palette.fontUi}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'bottom';
      ctx.fillText(labels.state, padX, botTop - 4);

      ctx.strokeStyle = palette.rule;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padX, midY);
      ctx.lineTo(view.w - padX, midY);
      ctx.stroke();

      const dims = c.origState.length;
      const groupW = (view.w - 2 * padX) / dims;
      const barW = Math.min(22, groupW * 0.32);

      for (let k = 0; k < dims; k++) {
        const gx = padX + (k + 0.5) * groupW;
        const vOrig = c.origState[k];
        const vPerm = c.permState[k];
        const scale = botH * 0.44;

        // Original bar (cold blue)
        ctx.fillStyle = palette.cold;
        ctx.fillRect(gx - barW - 2, vOrig >= 0 ? midY - vOrig * scale : midY, barW, Math.abs(vOrig) * scale);

        // Permuted bar (green if invariant, hot red if drifted!)
        ctx.fillStyle = enc === 'set2set' ? palette.work : palette.hot;
        ctx.fillRect(gx + 2, vPerm >= 0 ? midY - vPerm * scale : midY, barW, Math.abs(vPerm) * scale);

        ctx.fillStyle = palette.ink2;
        ctx.font = `600 10px ${palette.fontUi}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        ctx.fillText(`q[${k + 1}]`, gx, botBottom + 4);
      }
    },
    { worldWidth: 10, worldHeight: 8, animate: false },
  );

  useEffect(() => {
    invalidate();
  }, [encoder, shuffled, processSteps, invalidate]);

  useEffect(
    () =>
      subscribeSteps(props.id, (st) => {
        if (st.encoder === 'set2set' || st.encoder === 'rnn') setEncoder(st.encoder);
        if (typeof st.shuffled === 'boolean') setShuffled(st.shuffled);
        if (typeof st.processSteps === 'number') setProcessSteps(st.processSteps);
      }),
    [props.id],
  );

  useEffect(() => {
    if (encoder === 'rnn' && shuffled) markTask(`${props.id}:shuffle-rnn`);
    if (encoder === 'set2set' && shuffled) markTask(`${props.id}:shuffle-set2set`);
    if (processSteps >= 4) markTask(`${props.id}:multi-step`);
  }, [encoder, shuffled, processSteps, props.id]);

  const reset = () => {
    setEncoder(initEnc);
    setShuffled(initShuf);
    setProcessSteps(initP);
  };

  const isInv = cmp.drift < 1e-9;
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
      live={`${encoder}: P=${processSteps}, drift=${cmp.drift.toFixed(4)}, invariant=${isInv}`}
      readout={
        <div class="sim-stats">
          <div class="stat">
            <span>{t.readout.drift}</span>
            <strong class="q" data-testid="set-drift">
              {cmp.drift.toFixed(4)}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.steps}</span>
            <strong class="q" data-testid="set-steps">
              {processSteps}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.invariant}</span>
            <strong class="q" data-testid="set-invariance">
              {isInv ? t.yes : t.no}
            </strong>
          </div>
        </div>
      }
      controls={
        <>
          <div class="sim-row">
            {(['set2set', 'rnn'] as SetEncoderMode[]).map((m) => (
              <Toggle key={m} label={t.modes[m]} on={encoder === m} onChange={() => setEncoder(m)} />
            ))}
            <Toggle label={t.shuffleLabel} on={shuffled} onChange={() => setShuffled((v) => !v)} />
          </div>
          <Slider
            label={t.sliders.steps}
            value={processSteps}
            min={1}
            max={6}
            step={1}
            format={(v) => String(v)}
            onChange={setProcessSteps}
          />
        </>
      }
    />
  );
}
