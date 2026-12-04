/**
 * Live figure 8.1a: Stacked RNN/LSTM Regularization (Zaremba 2014 vs Naive vs Variational).
 * Top: unrolled L-layer × T-step computational graph showing clean solid horizontal memory highways
 * vs dashed dropout-masked edges. Bottom: memory survival curve across time lag Δt = 0..T−1.
 */

import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import { simulateRnnDropoutGrid, type RnnDropoutMode } from '~/dl/rnnReg';
import type { Lang } from '~/i18n';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { useFigureCanvas } from './core/canvas';
import { arrow, withAlpha } from './core/ink';
import SimShell, { Slider, Toggle, type TaskDef } from './core/SimShell';

export interface RnnDropoutFlowProps {
  id: string;
  lang: Lang;
  mode?: RnnDropoutMode;
  p?: number;
  layers?: number;
  steps?: number;
  tasks?: string[];
}

const COPY = {
  en: {
    aria: 'Unrolled stacked RNN grid comparing Zaremba non-recurrent dropout, naive dropout, and variational locked-mask dropout',
    modes: {
      zaremba: 'Zaremba (vertical only)',
      naive: 'Naive (all edges)',
      variational: 'Variational (locked mask)',
    } as Record<RnnDropoutMode, string>,
    sliders: { p: 'Dropout rate p', layers: 'Layers L', steps: 'Time steps T' },
    readout: { survival: 'Memory at lag T−1', masks: 'Masks on path', valPpl: 'Val PPL (stylised)' },
    legend: { clean: 'Clean recurrent highway', dropped: 'Dropout applied' },
    axis: { lag: 'Lag Δt', surv: 'Survival' },
    tasks: {
      'naive-collapse': 'Switch to Naive (all edges) at p = 0.5 and watch memory survival collapse toward 0%.',
      'zaremba-highway': 'Switch back to Zaremba (vertical only) and confirm horizontal memory stays at 100%.',
      'high-p': 'Increase T to at least 12 and compare Masks on path between Zaremba and Naive.',
    } as Record<string, string>,
  },
  he: {
    aria: 'רשת RNN מוערמת פרושה בזמן המשווה בין Dropout לא-חוזר של זרמבה, Dropout נאיבי ו-Dropout וריאציוני בעל מסכה נעולה',
    modes: {
      zaremba: 'זרמבה (אנכי בלבד)',
      naive: 'נאיבי (כל הקשתות)',
      variational: 'וריאציוני (מסכה נעולה)',
    } as Record<RnnDropoutMode, string>,
    sliders: { p: 'שיעור Dropout ⁦p⁩', layers: 'שכבות ⁦L⁩', steps: 'צעדי זמן ⁦T⁩' },
    readout: { survival: 'שרידות זיכרון ב-⁦T−1⁩', masks: 'מסכות בנתיב', valPpl: '⁦Val PPL⁩ (מודל)' },
    legend: { clean: 'נתיב חוזר נקי', dropped: 'קשת עם Dropout' },
    axis: { lag: 'השהיה Δt', surv: 'שרידות' },
    tasks: {
      'naive-collapse': 'עברו אל נאיבי (כל הקשתות) ב-⁦p = 0.5⁩ וראו כיצד שרידות הזיכרון קורסת ל-⁦0%⁩.',
      'zaremba-highway': 'חזרו אל זרמבה (אנכי בלבד) וודאו שהזיכרון האופקי נשאר ⁦100%⁩.',
      'high-p': 'הגדילו את ⁦T⁩ ללפחות 12 והשוו את מספר המסכות בנתיב בין זרמבה לנאיבי.',
    } as Record<string, string>,
  },
};

export default function RnnDropoutFlow(props: RnnDropoutFlowProps) {
  const t = COPY[props.lang];
  const initMode: RnnDropoutMode = props.mode ?? 'zaremba';
  const initP = props.p ?? 0.5;
  const initL = props.layers ?? 2;
  const initT = props.steps ?? 8;

  const [mode, setMode] = useState<RnnDropoutMode>(initMode);
  const [p, setP] = useState(initP);
  const [layers, setLayers] = useState(initL);
  const [steps, setSteps] = useState(initT);
  const [seed, setSeed] = useState(42);

  const sample = useMemo(() => simulateRnnDropoutGrid(mode, p, layers, steps, seed, 200), [mode, p, layers, steps, seed]);

  const ref = useRef({ mode, p, layers, steps, sample });
  ref.current = { mode, p, layers, steps, sample };

  const { canvasRef, invalidate } = useFigureCanvas(
    ({ ctx, view, palette }) => {
      const { mode: m, p: dp, layers: L, steps: T, sample: sm } = ref.current;
      ctx.fillStyle = palette.paper;
      ctx.fillRect(0, 0, view.w, view.h);

      const topH = Math.round(view.h * 0.58);
      const padX = 36;
      const padTop = 28;
      const gridW = view.w - 2 * padX;
      const gridH = topH - padTop - 22;

      const cols = Math.min(T, 8);
      const cellDx = cols > 1 ? gridW / (cols - 1) : 0;
      const cellDy = L > 0 ? gridH / (L + 1) : gridH / 2;

      const nodePos = (l: number, c: number): [number, number] => [
        padX + (cols > 1 ? c * cellDx : gridW / 2),
        padTop + gridH - l * cellDy,
      ];

      // Draw vertical edges (always masked when p > 0)
      for (let l = 0; l <= L; l++) {
        for (let c = 0; c < cols; c++) {
          const [x1, y1] = nodePos(l, c);
          const [x2, y2] = nodePos(l + 1, c);
          const isMasked = dp > 0;
          ctx.save();
          if (isMasked) ctx.setLineDash([5, 4]);
          arrow(ctx, x1, y1 - 11, x2, y2 + 11, {
            color: isMasked ? palette.hot : palette.work,
            width: 2.1,
            head: 7,
          });
          ctx.restore();
        }
      }

      // Draw horizontal recurrent edges (layers 1..L)
      for (let l = 1; l <= L; l++) {
        for (let c = 0; c < cols - 1; c++) {
          const [x1, y1] = nodePos(l, c);
          const [x2, y2] = nodePos(l, c + 1);
          const isMasked = m !== 'zaremba' && dp > 0;
          ctx.save();
          if (isMasked) ctx.setLineDash(m === 'variational' ? [8, 3] : [4, 4]);
          arrow(ctx, x1 + 13, y1, x2 - 13, y2, {
            color: isMasked ? (m === 'variational' ? palette.entropy : palette.hot) : palette.work,
            width: isMasked ? 2.1 : 2.8,
            head: 7,
          });
          ctx.restore();
        }
      }

      // Draw nodes: inputs (l=0), recurrent cells (1..L), outputs (L+1)
      ctx.font = `600 10px ${palette.fontUi}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      for (let c = 0; c < cols; c++) {
        const [ix, iy] = nodePos(0, c);
        ctx.fillStyle = palette.paper2;
        ctx.strokeStyle = palette.ink2;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(ix, iy, 9, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = palette.ink;
        ctx.fillText(`x${c}`, ix, iy + 0.5);

        for (let l = 1; l <= L; l++) {
          const [hx, hy] = nodePos(l, c);
          ctx.fillStyle = withAlpha(m === 'zaremba' ? palette.work : m === 'variational' ? palette.entropy : palette.hot, 0.16);
          ctx.strokeStyle = m === 'zaremba' ? palette.work : m === 'variational' ? palette.entropy : palette.hot;
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.roundRect(hx - 12, hy - 10, 24, 20, 5);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = palette.ink;
          ctx.fillText(`h${l}`, hx, hy + 0.5);
        }

        const [ox, oy] = nodePos(L + 1, c);
        ctx.fillStyle = palette.paper2;
        ctx.strokeStyle = palette.cold;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(ox, oy, 9, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = palette.ink;
        ctx.fillText(`y${c}`, ox, oy + 0.5);
      }

      // Bottom plot: analytical + Monte Carlo memory survival across lag Δt = 0..T-1
      const plotTop = topH + 14;
      const plotBottom = view.h - 28;
      const plotH = Math.max(40, plotBottom - plotTop);
      const plotLeft = padX + 8;
      const plotRight = view.w - padX;
      const plotW = Math.max(60, plotRight - plotLeft);

      ctx.strokeStyle = palette.rule;
      ctx.lineWidth = 1;
      ctx.strokeRect(plotLeft, plotTop, plotW, plotH);

      // Reference 100% and 50% lines
      ctx.fillStyle = palette.ink2;
      ctx.font = `500 10px ${palette.fontUi}`;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText('100%', plotLeft - 5, plotTop + 4);
      ctx.fillText('0%', plotLeft - 5, plotBottom - 2);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(`Δt = 0 … ${T - 1}`, (plotLeft + plotRight) / 2, plotBottom + 6);

      // Draw curves for both Zaremba (reference dashed green) and current mode (bold)
      const drawCurve = (vals: number[], color: string, width: number, dash?: number[]) => {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        if (dash) ctx.setLineDash(dash);
        ctx.beginPath();
        vals.forEach((v, i) => {
          const x = plotLeft + (T > 1 ? (i / (T - 1)) * plotW : plotW / 2);
          const y = plotBottom - v * plotH;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.restore();
      };

      const naiveRef = Array.from({ length: T }, (_, dt) => Math.pow(1 - dp, dt));
      drawCurve(naiveRef, withAlpha(palette.hot, 0.45), 1.6, [4, 4]);
      drawCurve(
        sm.survivalCurve,
        m === 'zaremba' ? palette.work : m === 'variational' ? palette.entropy : palette.hot,
        2.8,
      );
      // Monte Carlo dots
      for (let i = 0; i < T; i++) {
        const x = plotLeft + (T > 1 ? (i / (T - 1)) * plotW : plotW / 2);
        const y = plotBottom - sm.simulatedRetention[i] * plotH;
        ctx.fillStyle = palette.ink;
        ctx.beginPath();
        ctx.arc(x, y, 3, 0, Math.PI * 2);
        ctx.fill();
      }
    },
    { worldWidth: 10, worldHeight: 8, animate: false },
  );

  useEffect(() => {
    invalidate();
  }, [mode, p, layers, steps, seed, invalidate]);

  useEffect(
    () =>
      subscribeSteps(props.id, (st) => {
        if (st.mode === 'zaremba' || st.mode === 'naive' || st.mode === 'variational') setMode(st.mode);
        if (typeof st.p === 'number') setP(st.p);
        if (typeof st.layers === 'number') setLayers(st.layers);
        if (typeof st.steps === 'number') setSteps(st.steps);
      }),
    [props.id],
  );

  useEffect(() => {
    if (mode === 'naive' && p >= 0.4) markTask(`${props.id}:naive-collapse`);
    if (mode === 'zaremba' && p >= 0.3) markTask(`${props.id}:zaremba-highway`);
    if (steps >= 12) markTask(`${props.id}:high-p`);
  }, [mode, p, steps, props.id]);

  const reset = () => {
    setMode(initMode);
    setP(initP);
    setLayers(initL);
    setSteps(initT);
    setSeed(42);
  };

  const finalSurv = sample.survivalCurve[sample.survivalCurve.length - 1] ?? 1;
  const taskDefs: TaskDef[] = (props.tasks ?? [])
    .filter((id) => id in t.tasks)
    .map((id) => ({ id, label: t.tasks[id] }));

  return (
    <SimShell
      fig={props.id}
      lang={props.lang}
      label={t.aria}
      canvasRef={canvasRef}
      aspect={1.12}
      onReset={reset}
      tasks={taskDefs}
      live={`${mode}: p=${p.toFixed(2)}, survival=${(finalSurv * 100).toFixed(1)}%, masks=${sample.pathMasks}`}
      readout={
        <div class="sim-stats">
          <div class="stat">
            <span>{t.readout.survival}</span>
            <strong class="q" data-testid="reg-survival">
              {(finalSurv * 100).toFixed(1)}%
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.masks}</span>
            <strong class="q" data-testid="reg-masks">
              {sample.pathMasks}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.valPpl}</span>
            <strong class="q" data-testid="reg-ppl">
              {sample.valPerplexity.toFixed(1)}
            </strong>
          </div>
        </div>
      }
      controls={
        <>
          <div class="sim-row">
            {(['zaremba', 'naive', 'variational'] as RnnDropoutMode[]).map((m) => (
              <Toggle key={m} label={t.modes[m]} on={mode === m} onChange={() => setMode(m)} />
            ))}
          </div>
          <Slider label={t.sliders.p} value={p} min={0} max={0.7} step={0.05} format={(v) => v.toFixed(2)} onChange={setP} />
          <Slider label={t.sliders.layers} value={layers} min={1} max={4} step={1} format={(v) => String(v)} onChange={setLayers} />
          <Slider label={t.sliders.steps} value={steps} min={4} max={16} step={1} format={(v) => String(v)} onChange={setSteps} />
        </>
      }
    />
  );
}
