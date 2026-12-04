/**
 * Live figure 11.1a: Pointer Networks on 2D Convex Hull & TSP.
 * Left panel: 2D point cloud P_1..P_n with emitted polygon/tour edges, numbered nodes, visited
 * crosses, and glowing pointer ring showing P(C_i = j | C_{<i}, P) over all n input indices.
 * Right panel: live pointer distribution bar chart over indices 1..n (showing variable output
 * vocabulary size n changing seamlessly with the slider and visited-index −∞ masking).
 */

import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import { generatePointCloud, simulatePointerDecoding, type PointerTask } from '~/dl/pointer';
import type { Lang } from '~/i18n';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { useFigureCanvas } from './core/canvas';
import { arrow, withAlpha } from './core/ink';
import SimShell, { Slider, Toggle, type TaskDef } from './core/SimShell';

export interface PointerHullProps {
  id: string;
  lang: Lang;
  task?: PointerTask;
  n?: number;
  step?: number;
  maskVisited?: boolean;
  tasks?: string[];
}

const COPY = {
  en: {
    aria: 'Pointer Network selecting vertices of a 2D convex hull or TSP tour directly from n input points',
    modes: { hull: '2D Convex Hull', tsp: 'TSP Tour' } as Record<PointerTask, string>,
    maskLabel: 'Mask visited (−∞)',
    sliders: { n: 'Input points n (vocab size)', step: 'Pointer step i' },
    readout: { n: 'Output vocab n', target: 'Pointed index', prob: 'P(Cᵢ = j*)' },
    barsTitle: 'P(Cᵢ = j)',
    tasks: {
      'step-hull': 'Advance Pointer step i ≥ 3 on 2D Convex Hull to watch the pointer trace vertices around the boundary.',
      'generalise-n': 'Change Input points n to ≥ 14 and observe the output softmax grow to size n with zero new weights.',
      'tsp-mask': 'Switch to TSP Tour and toggle Mask visited (−∞) to confirm already-visited cities stay at 0%.',
    } as Record<string, string>,
  },
  he: {
    aria: 'רשת מצביע הבוחרת קודקודי קמור דו-ממדי או מסלול סוכן נוסע ישירות מתוך n נקודות קלט',
    modes: { hull: 'קמור דו-ממדי (Convex Hull)', tsp: 'מסלול TSP' } as Record<PointerTask, string>,
    maskLabel: 'מיסוך מבוקרים (⁦−∞⁩)',
    sliders: { n: 'נקודות קלט ⁦n⁩ (אוצר מילים)', step: 'צעד מצביע ⁦i⁩' },
    readout: { n: 'אוצר פלט ⁦n⁩', target: 'אינדקס נבחר', prob: '⁦P(Cᵢ = j*)⁩' },
    barsTitle: 'P(Cᵢ = j)',
    tasks: {
      'step-hull': 'קדמו את צעד המצביע ל-⁦i ≥ 3⁩ בקמור דו-ממדי כדי לראות את המצביע עוקב אחר קודקודי השפה.',
      'generalise-n': 'שנו את מספר הנקודות ל-⁦n ≥ 14⁩ וראו ש-softmax הפלט גדל ל-⁦n⁩ בלי אף משקולת חדשה.',
      'tsp-mask': 'עברו למסלול TSP והפעילו מיסוך מבוקרים (⁦−∞⁩) כדי לוודא שערים שביקרנו בהן נשארות על ⁦0%⁩.',
    } as Record<string, string>,
  },
};

export default function PointerHull(props: PointerHullProps) {
  const t = COPY[props.lang];
  const initTask: PointerTask = props.task ?? 'hull';
  const initN = props.n ?? 10;
  const initStep = props.step ?? 2;
  const initMask = props.maskVisited ?? true;

  const [task, setTask] = useState<PointerTask>(initTask);
  const [n, setN] = useState(initN);
  const [step, setStep] = useState(initStep);
  const [maskVisited, setMaskVisited] = useState(initMask);

  const points = useMemo(() => generatePointCloud(n, 11), [n]);
  const sim = useMemo(
    () => simulatePointerDecoding(points, task, step, maskVisited, 0.7),
    [points, task, step, maskVisited],
  );

  const ref = useRef({ points, sim, task, barsTitle: t.barsTitle });
  ref.current = { points, sim, task, barsTitle: t.barsTitle };

  const { canvasRef, invalidate } = useFigureCanvas(
    ({ ctx, view, palette }) => {
      const { points: pts, sim: s, barsTitle } = ref.current;
      ctx.fillStyle = palette.paper;
      ctx.fillRect(0, 0, view.w, view.h);

      const splitX = Math.round(view.w * 0.62);
      const pad = 22;
      const plotW = splitX - 2 * pad;
      const plotH = view.h - 2 * pad;

      const toPx = (p: { x: number; y: number }): [number, number] => [
        pad + p.x * plotW,
        pad + (1 - p.y) * plotH,
      ];

      // Frame left 2D geometric canvas
      ctx.strokeStyle = palette.rule;
      ctx.lineWidth = 1;
      ctx.strokeRect(pad, pad, plotW, plotH);

      // Draw faint full ground-truth polygon/tour outline
      if (s.sequence.length >= 2) {
        ctx.save();
        ctx.strokeStyle = withAlpha(palette.ink2, 0.28);
        ctx.setLineDash([4, 4]);
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        s.sequence.forEach((idx, k) => {
          const [x, y] = toPx(pts[idx]);
          if (k === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.closePath();
        ctx.stroke();
        ctx.restore();
      }

      // Draw emitted pointer arrows up to current step
      for (let k = 0; k < s.step; k++) {
        const [x1, y1] = toPx(pts[s.sequence[k]]);
        const [x2, y2] = toPx(pts[s.sequence[k + 1]]);
        arrow(ctx, x1, y1, x2, y2, {
          color: k === s.step - 1 ? palette.hot : palette.work,
          width: k === s.step - 1 ? 2.6 : 2.0,
          head: 7,
        });
      }

      // Draw points with probability halo + accessible index labels
      ctx.font = `600 9.5px ${palette.fontUi}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      pts.forEach((p, j) => {
        const [px, py] = toPx(p);
        const prob = s.probs[j];
        const isTarget = j === s.targetIdx;
        const isVis = s.visited[j];

        if (prob > 0.02) {
          ctx.fillStyle = withAlpha(isTarget ? palette.hot : palette.cold, 0.14 + 0.35 * prob);
          ctx.beginPath();
          ctx.arc(px, py, 10 + 18 * prob, 0, Math.PI * 2);
          ctx.fill();
        }

        ctx.fillStyle = isTarget
          ? palette.hot
          : isVis
            ? palette.work
            : palette.paper2;
        ctx.strokeStyle = isTarget ? palette.hot : isVis ? palette.work : palette.ink2;
        ctx.lineWidth = isTarget ? 2.2 : 1.4;
        ctx.beginPath();
        ctx.arc(px, py, 9.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = isTarget || isVis ? palette.paper : palette.ink;
        ctx.fillText(String(j + 1), px, py + 0.5);
      });

      // Right panel: pointer probability distribution over variable vocabulary 1..n
      const barLeft = splitX + 26;
      const barRight = view.w - 14;
      const barW = Math.max(40, barRight - barLeft);
      const barTop = pad + 16;
      const barH = view.h - pad - barTop;
      const rowH = barH / pts.length;

      ctx.fillStyle = palette.ink;
      ctx.font = `700 10.5px ${palette.fontUi}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'bottom';
      ctx.fillText(`${barsTitle} (n=${pts.length})`, barLeft, barTop - 4);

      pts.forEach((_, j) => {
        const y = barTop + j * rowH;
        const prob = s.probs[j];
        const isTarget = j === s.targetIdx;
        const isVis = s.visited[j];

        ctx.fillStyle = palette.ink2;
        ctx.font = `600 9px ${palette.fontUi}`;
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(`P${j + 1}`, barLeft - 4, y + rowH / 2);

        // Background track
        ctx.fillStyle = withAlpha(palette.rule, 0.35);
        ctx.fillRect(barLeft, y + 1.5, barW, Math.max(3, rowH - 3));

        // Bar
        ctx.fillStyle = isTarget ? palette.hot : isVis ? palette.ink2 : palette.cold;
        ctx.fillRect(barLeft, y + 1.5, prob * barW, Math.max(3, rowH - 3));
      });
    },
    { worldWidth: 10, worldHeight: 8, animate: false },
  );

  useEffect(() => {
    invalidate();
  }, [task, n, step, maskVisited, invalidate]);

  useEffect(
    () =>
      subscribeSteps(props.id, (st) => {
        if (st.task === 'hull' || st.task === 'tsp') setTask(st.task);
        if (typeof st.n === 'number') setN(st.n);
        if (typeof st.step === 'number') setStep(st.step);
        if (typeof st.maskVisited === 'boolean') setMaskVisited(st.maskVisited);
      }),
    [props.id],
  );

  useEffect(() => {
    if (task === 'hull' && sim.step >= 2) markTask(`${props.id}:step-hull`);
    if (n >= 14) markTask(`${props.id}:generalise-n`);
    if (task === 'tsp' && maskVisited) markTask(`${props.id}:tsp-mask`);
  }, [task, n, sim.step, maskVisited, props.id]);

  const reset = () => {
    setTask(initTask);
    setN(initN);
    setStep(initStep);
    setMaskVisited(initMask);
  };

  const maxStep = Math.max(1, sim.sequence.length);
  const taskDefs: TaskDef[] = (props.tasks ?? [])
    .filter((id) => id in t.tasks)
    .map((id) => ({ id, label: t.tasks[id] }));

  return (
    <SimShell
      fig={props.id}
      lang={props.lang}
      label={t.aria}
      canvasRef={canvasRef}
      aspect={1.25}
      onReset={reset}
      tasks={taskDefs}
      live={`${task}: n=${n}, step=${sim.step + 1}/${maxStep}, pointed=P${sim.predictedIdx + 1} (${(sim.probs[sim.predictedIdx] * 100).toFixed(0)}%)`}
      readout={
        <div class="sim-stats">
          <div class="stat">
            <span>{t.readout.n}</span>
            <strong class="q" data-testid="ptr-n">
              {n}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.target}</span>
            <strong class="q" data-testid="ptr-target">
              P{sim.predictedIdx + 1}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.prob}</span>
            <strong class="q" data-testid="ptr-prob">
              {(sim.probs[sim.predictedIdx] * 100).toFixed(1)}%
            </strong>
          </div>
        </div>
      }
      controls={
        <>
          <div class="sim-row">
            {(['hull', 'tsp'] as PointerTask[]).map((m) => (
              <Toggle key={m} label={t.modes[m]} on={task === m} onChange={() => setTask(m)} />
            ))}
            <Toggle label={t.maskLabel} on={maskVisited} onChange={() => setMaskVisited((v) => !v)} />
          </div>
          <Slider label={t.sliders.n} value={n} min={5} max={18} step={1} format={(v) => String(v)} onChange={setN} />
          <Slider
            label={t.sliders.step}
            value={sim.step + 1}
            min={1}
            max={maxStep}
            step={1}
            format={(v) => `${v} / ${maxStep}`}
            onChange={(v) => setStep(v - 1)}
          />
        </>
      }
    />
  );
}
