/**
 * Live figure 9.1a: Seq2Seq Encoder–Decoder, Thought-Vector Bottleneck & Source Reversal.
 * Top: unrolled Encoder (x_1..x_T in Forward or Reversed order) -> fixed-width Thought Vector v ->
 * Decoder (y_1..y_T), with the x_1 -> y_1 minimal-lag arc highlighted (T steps vs 1 step).
 * Bottom: WMT-style BLEU vs sentence length curve showing the bottleneck drop and reversal/beam gains.
 */

import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import { lagStats, seq2seqBleuCurve, type SourceOrder } from '~/dl/seq2seq';
import type { Lang } from '~/i18n';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { useFigureCanvas } from './core/canvas';
import { arrow, withAlpha } from './core/ink';
import SimShell, { Slider, Toggle, type TaskDef } from './core/SimShell';

export interface Seq2SeqBottleneckProps {
  id: string;
  lang: Lang;
  order?: SourceOrder;
  srcLen?: number;
  beam?: number;
  hiddenDim?: number;
  tasks?: string[];
}

const COPY = {
  en: {
    aria: 'Seq2Seq encoder-decoder diagram comparing forward and reversed source order, thought-vector bottleneck, and BLEU vs sentence length',
    orders: { forward: 'Forward source (x₁…xₜ)', reversed: 'Reversed source (xₜ…x₁)' } as Record<SourceOrder, string>,
    sliders: { srcLen: 'Sentence length T', beam: 'Beam width B', hiddenDim: 'Thought dim H' },
    readout: { minLag: 'Min lag (x₁→y₁)', avgLag: 'Avg lag', bleu: 'BLEU at T' },
    labels: { enc: 'Encoder', thought: 'v', dec: 'Decoder', lenAxis: 'Sentence length T', bleuAxis: 'BLEU' },
    tasks: {
      'reverse-source': 'Switch to Reversed source and confirm Min lag (x₁→y₁) drops from T to 1 while Avg lag stays T.',
      'long-bottleneck': 'Slide Sentence length T ≥ 45 and watch Forward BLEU plunge across the bottleneck.',
      'beam-search': 'Raise Beam width B from 1 (greedy) to ≥ 4 and watch BLEU climb.',
    } as Record<string, string>,
  },
  he: {
    aria: 'תרשים מקודד-מפענח Seq2Seq המשווה סדר מקור ישר מול הפוך, צוואר הבקבוק של וקטור המחשבה וציון BLEU מול אורך המשפט',
    orders: { forward: 'מקור ישר (⁦x₁…xₜ⁩)', reversed: 'מקור הפוך (⁦xₜ…x₁⁩)' } as Record<SourceOrder, string>,
    sliders: { srcLen: 'אורך משפט ⁦T⁩', beam: 'רוחב אלומה ⁦B⁩', hiddenDim: 'ממד וקטור מחשבה ⁦H⁩' },
    readout: { minLag: 'השהיה מינ׳ (⁦x₁→y₁⁩)', avgLag: 'השהיה ממוצעת', bleu: '⁦BLEU⁩ ב-⁦T⁩' },
    labels: { enc: 'מקודד', thought: 'v', dec: 'מפענח', lenAxis: 'אורך משפט T', bleuAxis: 'BLEU' },
    tasks: {
      'reverse-source': 'עברו למקור הפוך וודאו שההשהיה המינימלית (⁦x₁→y₁⁩) צונחת מ-⁦T⁩ ל-⁦1⁩ בעוד ההשהיה הממוצעת נשארת ⁦T⁩.',
      'long-bottleneck': 'הזיזו את אורך המשפט ⁦T ≥ 45⁩ וראו את צניחת ה-⁦BLEU⁩ בשיטה הישרה דרך צוואר הבקבוק.',
      'beam-search': 'העלו את רוחב האלומה ⁦B⁩ מ-1 (חמדני) ל-⁦≥ 4⁩ וראו את העלייה ב-⁦BLEU⁩.',
    } as Record<string, string>,
  },
};

const LENGTH_GRID = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60];

export default function Seq2SeqBottleneck(props: Seq2SeqBottleneckProps) {
  const t = COPY[props.lang];
  const initOrder: SourceOrder = props.order ?? 'forward';
  const initLen = props.srcLen ?? 12;
  const initBeam = props.beam ?? 1;
  const initH = props.hiddenDim ?? 512;

  const [order, setOrder] = useState<SourceOrder>(initOrder);
  const [srcLen, setSrcLen] = useState(initLen);
  const [beam, setBeam] = useState(initBeam);
  const [hiddenDim, setHiddenDim] = useState(initH);

  const stats = useMemo(() => lagStats(srcLen, order), [srcLen, order]);
  const curveCurr = useMemo(() => seq2seqBleuCurve(order, hiddenDim, beam, LENGTH_GRID), [order, hiddenDim, beam]);
  const curveOther = useMemo(
    () => seq2seqBleuCurve(order === 'forward' ? 'reversed' : 'forward', hiddenDim, beam, LENGTH_GRID),
    [order, hiddenDim, beam],
  );
  const bleuAtT = useMemo(() => seq2seqBleuCurve(order, hiddenDim, beam, [srcLen])[0], [order, hiddenDim, beam, srcLen]);

  const ref = useRef({ order, srcLen, beam, hiddenDim, curveCurr, curveOther, bleuAtT, labels: t.labels });
  ref.current = { order, srcLen, beam, hiddenDim, curveCurr, curveOther, bleuAtT, labels: t.labels };

  const { canvasRef, invalidate } = useFigureCanvas(
    ({ ctx, view, palette }) => {
      const { order: ord, srcLen: T, curveCurr: cc, curveOther: co, bleuAtT: curBleu, labels } = ref.current;
      ctx.fillStyle = palette.paper;
      ctx.fillRect(0, 0, view.w, view.h);

      const topH = Math.round(view.h * 0.54);
      const padX = 28;
      const midY = Math.round(topH * 0.56);

      // Show K=4 representative tokens in the encoder and K=4 in the decoder
      const K = 4;
      const totalSlots = 2 * K + 1; // K encoder + 1 thought vector + K decoder
      const slotW = (view.w - 2 * padX) / (totalSlots - 1);
      const slotX = (idx: number) => padX + idx * slotW;

      const encTokens = ord === 'forward' ? ['x₁', 'x₂', '…', 'xₜ'] : ['xₜ', '…', 'x₂', 'x₁'];
      const decTokens = ['y₁', 'y₂', '…', 'yₜ'];

      // Draw recurrent chain arrows across encoder -> v -> decoder
      for (let i = 0; i < totalSlots - 1; i++) {
        const x1 = slotX(i) + 14;
        const x2 = slotX(i + 1) - 14;
        arrow(ctx, x1, midY, x2, midY, { color: palette.ink2, width: 1.8, head: 6 });
      }

      // Draw curved lag arc from x_1 to y_1!
      const x1Slot = ord === 'forward' ? 0 : K - 1;
      const y1Slot = K + 1;
      const arcX1 = slotX(x1Slot);
      const arcX2 = slotX(y1Slot);
      const arcH = ord === 'forward' ? 46 : 30;
      ctx.save();
      ctx.strokeStyle = ord === 'reversed' ? palette.work : palette.hot;
      ctx.lineWidth = 2.4;
      if (ord === 'forward') ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(arcX1, midY - 14);
      ctx.quadraticCurveTo((arcX1 + arcX2) / 2, midY - 14 - arcH, arcX2, midY - 14);
      ctx.stroke();
      ctx.restore();

      // Label the lag arc
      ctx.fillStyle = ord === 'reversed' ? palette.work : palette.hot;
      ctx.font = `700 11px ${palette.fontUi}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(
        ord === 'reversed' ? 'x₁ → y₁: lag = 1' : `x₁ → y₁: lag = T = ${T}`,
        (arcX1 + arcX2) / 2,
        midY - 16 - arcH * 0.56,
      );

      // Draw encoder cells, bottleneck vector v, decoder cells
      ctx.font = `600 11px ${palette.fontUi}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';

      for (let i = 0; i < K; i++) {
        const cx = slotX(i);
        const isFirst = (ord === 'forward' && i === 0) || (ord === 'reversed' && i === K - 1);
        ctx.fillStyle = withAlpha(isFirst ? palette.work : palette.cold, 0.16);
        ctx.strokeStyle = isFirst ? palette.work : palette.cold;
        ctx.lineWidth = isFirst ? 2.2 : 1.5;
        ctx.beginPath();
        ctx.roundRect(cx - 13, midY - 12, 26, 24, 5);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = palette.ink;
        ctx.fillText(encTokens[i], cx, midY + 0.5);
      }

      // Thought vector v (bottleneck diamond/pill)
      const vx = slotX(K);
      ctx.fillStyle = withAlpha(palette.entropy, 0.22);
      ctx.strokeStyle = palette.entropy;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.arc(vx, midY, 15, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = palette.ink;
      ctx.font = `700 12px ${palette.fontUi}`;
      ctx.fillText(labels.thought, vx, midY + 0.5);

      ctx.font = `600 11px ${palette.fontUi}`;
      for (let i = 0; i < K; i++) {
        const cx = slotX(K + 1 + i);
        const isFirst = i === 0;
        ctx.fillStyle = withAlpha(isFirst ? palette.work : palette.hot, 0.14);
        ctx.strokeStyle = isFirst ? palette.work : palette.hot;
        ctx.lineWidth = isFirst ? 2.2 : 1.5;
        ctx.beginPath();
        ctx.roundRect(cx - 13, midY - 12, 26, 24, 5);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = palette.ink;
        ctx.fillText(decTokens[i], cx, midY + 0.5);
      }

      // Group labels beneath encoder / decoder
      ctx.fillStyle = palette.ink2;
      ctx.font = `500 10px ${palette.fontUi}`;
      ctx.fillText(labels.enc, (slotX(0) + slotX(K - 1)) / 2, midY + 26);
      ctx.fillText(labels.dec, (slotX(K + 1) + slotX(2 * K)) / 2, midY + 26);

      // Bottom plot: BLEU vs sentence length T
      const plotTop = topH + 8;
      const plotBottom = view.h - 26;
      const plotH = Math.max(44, plotBottom - plotTop);
      const plotLeft = padX + 18;
      const plotRight = view.w - padX;
      const plotW = Math.max(80, plotRight - plotLeft);

      ctx.strokeStyle = palette.rule;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotLeft, plotTop, plotW, plotH);

      const maxBleu = 42;
      const xOfT = (len: number) => plotLeft + ((len - 5) / 55) * plotW;
      const yOfB = (b: number) => plotBottom - (Math.min(maxBleu, Math.max(0, b)) / maxBleu) * plotH;

      const drawBleu = (vals: number[], color: string, width: number, dash?: number[]) => {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        if (dash) ctx.setLineDash(dash);
        ctx.beginPath();
        vals.forEach((b, i) => {
          const x = xOfT(LENGTH_GRID[i]);
          const y = yOfB(b);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.restore();
      };

      drawBleu(co, withAlpha(palette.ink2, 0.45), 1.6, [4, 4]);
      drawBleu(cc, ord === 'reversed' ? palette.work : palette.hot, 2.8);

      // Marker at current T
      const mx = xOfT(T);
      const my = yOfB(curBleu);
      ctx.fillStyle = ord === 'reversed' ? palette.work : palette.hot;
      ctx.beginPath();
      ctx.arc(mx, my, 4.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = palette.ink2;
      ctx.font = `500 10px ${palette.fontUi}`;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText('40', plotLeft - 5, yOfB(40));
      ctx.fillText('0', plotLeft - 5, plotBottom);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(`${labels.lenAxis} (5 … 60)`, (plotLeft + plotRight) / 2, plotBottom + 6);
    },
    { worldWidth: 10, worldHeight: 8, animate: false },
  );

  useEffect(() => {
    invalidate();
  }, [order, srcLen, beam, hiddenDim, invalidate]);

  useEffect(
    () =>
      subscribeSteps(props.id, (st) => {
        if (st.order === 'forward' || st.order === 'reversed') setOrder(st.order);
        if (typeof st.srcLen === 'number') setSrcLen(st.srcLen);
        if (typeof st.beam === 'number') setBeam(st.beam);
        if (typeof st.hiddenDim === 'number') setHiddenDim(st.hiddenDim);
      }),
    [props.id],
  );

  useEffect(() => {
    if (order === 'reversed') markTask(`${props.id}:reverse-source`);
    if (srcLen >= 45) markTask(`${props.id}:long-bottleneck`);
    if (beam >= 4) markTask(`${props.id}:beam-search`);
  }, [order, srcLen, beam, props.id]);

  const reset = () => {
    setOrder(initOrder);
    setSrcLen(initLen);
    setBeam(initBeam);
    setHiddenDim(initH);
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
      aspect={1.15}
      onReset={reset}
      tasks={taskDefs}
      live={`${order}: T=${srcLen}, minLag=${stats.minLag}, avgLag=${stats.avgLag.toFixed(1)}, BLEU=${bleuAtT.toFixed(1)}`}
      readout={
        <div class="sim-stats">
          <div class="stat">
            <span>{t.readout.minLag}</span>
            <strong class="q" data-testid="s2s-minlag">
              {stats.minLag}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.avgLag}</span>
            <strong class="q" data-testid="s2s-avglag">
              {stats.avgLag.toFixed(1)}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.bleu}</span>
            <strong class="q" data-testid="s2s-bleu">
              {bleuAtT.toFixed(1)}
            </strong>
          </div>
        </div>
      }
      controls={
        <>
          <div class="sim-row">
            {(['forward', 'reversed'] as SourceOrder[]).map((o) => (
              <Toggle key={o} label={t.orders[o]} on={order === o} onChange={() => setOrder(o)} />
            ))}
          </div>
          <Slider label={t.sliders.srcLen} value={srcLen} min={5} max={60} step={1} format={(v) => String(v)} onChange={setSrcLen} />
          <Slider label={t.sliders.beam} value={beam} min={1} max={12} step={1} format={(v) => String(v)} onChange={setBeam} />
          <Slider label={t.sliders.hiddenDim} value={hiddenDim} min={128} max={1024} step={128} format={(v) => String(v)} onChange={setHiddenDim} />
        </>
      }
    />
  );
}
