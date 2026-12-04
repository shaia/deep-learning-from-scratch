/**
 * Live figure 15.1a: GPipe Synchronous Micro-Batch Pipeline Schedule & Memory Visualizer.
 * Top: Gantt timeline across K accelerator stages and 2(M + K − 1) clock slots showing
 * forward micro-batches (F1..FM), backward micro-batches (BM..B1), and hatched idle bubbles.
 * Bottom: Peak per-stage activation memory comparison with vs without rematerialization.
 */

import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import { activationMemoryReport, buildGpipeSchedule } from '~/dl/gpipe';
import type { Lang } from '~/i18n';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { useFigureCanvas } from './core/canvas';
import { withAlpha } from './core/ink';
import SimShell, { Slider, Toggle, type TaskDef } from './core/SimShell';

export interface PipelineScheduleProps {
  id: string;
  lang: Lang;
  K?: number;
  M?: number;
  recompute?: boolean;
  tasks?: string[];
}

const COPY = {
  en: {
    aria: 'Interactive GPipe pipeline parallelism Gantt schedule showing forward micro-batches, backward micro-batches, idle pipeline bubbles, and activation recomputation memory savings',
    sliders: {
      K: 'Accelerator stages K',
      M: 'Micro-batches M',
    },
    presets: {
      naive: 'Naive (M = 1)',
      balanced: 'GPipe (M = 4)',
      sweet: 'Sweet spot (M = 4K)',
    },
    recomputeLabel: 'Activation recomputation',
    readout: {
      bubble: 'Bubble overhead',
      util: 'GPU utilization',
      mem: 'Peak stage memory',
    },
    canvas: {
      ganttTitle: 'GPipe timeline: Forward (F), Backward (B), Idle bubble (hatched)',
      gpu: 'GPU',
      memTitle: 'Peak activation memory per stage (L = 64 layers, batch N = 64)',
      noRec: 'Standard backprop',
      withRec: 'With recomputation',
      sync: 'Sync update',
    },
    tasks: {
      'naive-bubble': 'Set M = 1 with K ≥ 4 to see naive model parallelism waste ≥ 75% of all GPU time as bubble.',
      'shrink-bubble': 'Increase micro-batches to M ≥ 4K so pipeline bubble drops below 20% (utilization > 80%).',
      'toggle-recompute': 'Enable Activation recomputation to slash peak per-stage activation memory.',
    } as Record<string, string>,
  },
  he: {
    aria: 'לוח זמנים אינטראקטיבי של מקביליות צינור GPipe המציג מיקרו-אצוות קדימה ולאחור, בועות סרק וחיסכון זיכרון באמצעות חישוב מחדש',
    sliders: {
      K: 'שלבי מאיצים ⁦K⁩',
      M: 'מיקרו-אצוות ⁦M⁩',
    },
    presets: {
      naive: 'נאיבי (⁦M = 1⁩)',
      balanced: '⁦GPipe (M = 4)⁩',
      sweet: 'נקודת מיטב (⁦M = 4K⁩)',
    },
    recomputeLabel: 'חישוב מחדש של אקטיבציות',
    readout: {
      bubble: 'תקורת בועה',
      util: 'ניצולת GPU',
      mem: 'שיא זיכרון לשלב',
    },
    canvas: {
      ganttTitle: 'ציר זמן GPipe: קדימה (F), לאחור (B), בועת סרק (מקווקוו)',
      gpu: 'GPU',
      memTitle: 'שיא זיכרון אקטיבציות לשלב (L = 64 שכבות, אצווה N = 64)',
      noRec: 'פעפוע רגיל',
      withRec: 'עם חישוב מחדש',
      sync: 'עדכון סינכרוני',
    },
    tasks: {
      'naive-bubble': 'קבעו ⁦M = 1⁩ עם ⁦K ≥ 4⁩ וראו כיצד מקביליות מודל נאיבית מבזבזת ⁦≥ 75%⁩ מזמן ה-GPU כבועה.',
      'shrink-bubble': 'הגדילו ל-⁦M ≥ 4K⁩ כך שתקורת הבועה תרד מתחת ל-⁦20%⁩ (ניצולת מעל ⁦80%⁩).',
      'toggle-recompute': 'הפעילו חישוב מחדש של אקטיבציות כדי לחתוך דרמטית את שיא הזיכרון לשלב.',
    } as Record<string, string>,
  },
};

export default function PipelineSchedule(props: PipelineScheduleProps) {
  const t = COPY[props.lang];
  const initK = props.K ?? 4;
  const initM = props.M ?? 4;
  const initRec = props.recompute ?? true;

  const [K, setK] = useState(initK);
  const [M, setM] = useState(initM);
  const [recompute, setRecompute] = useState(initRec);

  const sched = useMemo(() => buildGpipeSchedule(K, M), [K, M]);
  const mem = useMemo(() => activationMemoryReport(K, M, 64, 64), [K, M]);

  const ref = useRef({ sched, mem, recompute, canvas: t.canvas });
  ref.current = { sched, mem, recompute, canvas: t.canvas };

  const { canvasRef, invalidate } = useFigureCanvas(
    ({ ctx, view, palette }) => {
      const { sched: sc, mem: mm, recompute: rec, canvas: lbl } = ref.current;
      const w = view.w;
      const h = view.h;
      ctx.fillStyle = palette.paper;
      ctx.fillRect(0, 0, w, h);

      const pad = 14;
      const ganttTop = pad + 20;
      const ganttH = Math.round(h * 0.56);
      const labelW = 42;
      const gridX = pad + labelW;
      const gridW = w - gridX - pad - 12;

      ctx.fillStyle = palette.ink;
      ctx.font = `700 10.5px ${palette.fontUi}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(lbl.ganttTitle, pad, pad - 2, w - 2 * pad);

      const rowH = ganttH / sc.K;
      const colW = gridW / sc.totalSlots;

      for (let k = 0; k < sc.K; k++) {
        const y = ganttTop + k * rowH;
        ctx.fillStyle = palette.ink2;
        ctx.font = `600 10px ui-monospace, monospace`;
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(`${lbl.gpu}${k}`, gridX - 6, y + rowH / 2);

        for (let slot = 0; slot < sc.totalSlots; slot++) {
          const x = gridX + slot * colW;
          const cell = sc.grid[k][slot];

          if (cell.kind === 'idle') {
            ctx.fillStyle = withAlpha(palette.ink2, 0.08);
            ctx.fillRect(x + 0.5, y + 1, colW - 1, rowH - 2);
            // Hatch diagonal for accessibility (non-color bubble cue)
            ctx.strokeStyle = withAlpha(palette.ink2, 0.25);
            ctx.lineWidth = 0.8;
            ctx.beginPath();
            ctx.moveTo(x + 2, y + rowH - 3);
            ctx.lineTo(x + colW - 2, y + 3);
            ctx.stroke();
          } else {
            const isFwd = cell.kind === 'F';
            const baseCol = isFwd ? palette.work : palette.hot;
            ctx.fillStyle = withAlpha(baseCol, 0.82);
            ctx.fillRect(x + 0.5, y + 1, colW - 1, rowH - 2);
            ctx.strokeStyle = palette.paper;
            ctx.lineWidth = 0.8;
            ctx.strokeRect(x + 0.5, y + 1, colW - 1, rowH - 2);

            if (colW >= 15 && rowH >= 16) {
              ctx.fillStyle = palette.paper;
              ctx.font = `700 ${colW >= 24 ? 9.5 : 8}px ui-monospace, monospace`;
              ctx.textAlign = 'center';
              ctx.textBaseline = 'middle';
              ctx.fillText(`${cell.kind}${cell.microBatch}`, x + colW / 2, y + rowH / 2);
            }
          }
        }
      }

      // Sync barrier vertical line at right end of schedule
      const syncX = gridX + gridW + 2;
      ctx.strokeStyle = palette.ink;
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 2]);
      ctx.beginPath();
      ctx.moveTo(syncX, ganttTop - 2);
      ctx.lineTo(syncX, ganttTop + ganttH + 2);
      ctx.stroke();
      ctx.setLineDash([]);

      // Bottom panel: Peak per-stage activation memory comparison bars
      const memTop = ganttTop + ganttH + 20;
      ctx.fillStyle = palette.ink;
      ctx.font = `700 10.5px ${palette.fontUi}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(lbl.memTitle, pad, memTop, w - 2 * pad);

      const barX = pad;
      const barMaxW = w - 2 * pad;
      const barH = 16;
      const maxMem = Math.max(mm.withoutRecompute, 1);

      // Standard backprop bar
      const y1 = memTop + 18;
      ctx.fillStyle = withAlpha(palette.hot, rec ? 0.28 : 0.82);
      ctx.fillRect(barX, y1, barMaxW * (mm.withoutRecompute / maxMem), barH);
      ctx.fillStyle = palette.ink;
      ctx.font = `600 9.5px ui-monospace, monospace`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(`${lbl.noRec}: ${mm.withoutRecompute.toFixed(0)} units`, barX + 6, y1 + barH / 2);

      // Recomputation bar
      const y2 = y1 + barH + 8;
      ctx.fillStyle = withAlpha(palette.work, rec ? 0.85 : 0.28);
      ctx.fillRect(barX, y2, Math.max(8, barMaxW * (mm.withRecompute / maxMem)), barH);
      ctx.fillStyle = palette.ink;
      ctx.fillText(
        `${lbl.withRec}: ${mm.withRecompute.toFixed(0)} units (${mm.savingsFactor.toFixed(1)}× smaller)`,
        barX + 6,
        y2 + barH / 2,
      );
    },
    { worldWidth: 10, worldHeight: 6.8, animate: false },
  );

  useEffect(() => {
    invalidate();
  }, [K, M, recompute, invalidate]);

  useEffect(
    () =>
      subscribeSteps(props.id, (p) => {
        if (typeof p.K === 'number') setK(p.K);
        if (typeof p.M === 'number') setM(p.M);
        if (typeof p.recompute === 'boolean') setRecompute(p.recompute);
      }),
    [props.id],
  );

  useEffect(() => {
    if (M === 1 && K >= 4) markTask(`${props.id}:naive-bubble`);
    if (M >= 4 * K) markTask(`${props.id}:shrink-bubble`);
    if (recompute) markTask(`${props.id}:toggle-recompute`);
  }, [K, M, recompute, props.id]);

  const reset = () => {
    setK(initK);
    setM(initM);
    setRecompute(initRec);
  };

  const activeMem = recompute ? mem.withRecompute : mem.withoutRecompute;
  const taskDefs: TaskDef[] = (props.tasks ?? [])
    .filter((id) => id in t.tasks)
    .map((id) => ({ id, label: t.tasks[id] }));

  return (
    <SimShell
      fig={props.id}
      lang={props.lang}
      label={t.aria}
      canvasRef={canvasRef}
      aspect={1.36}
      onReset={reset}
      tasks={taskDefs}
      live={`K=${K}, M=${M}, bubble=${(sched.bubbleFraction * 100).toFixed(1)}%, util=${(sched.utilization * 100).toFixed(1)}%`}
      readout={
        <div class="sim-stats">
          <div class="stat">
            <span>{t.readout.bubble}</span>
            <strong class="q" data-testid="gpipe-bubble">
              {(sched.bubbleFraction * 100).toFixed(1)}%
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.util}</span>
            <strong class="q" data-testid="gpipe-util">
              {(sched.utilization * 100).toFixed(1)}%
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.mem}</span>
            <strong class="q" data-testid="gpipe-mem">
              {activeMem.toFixed(0)} ({recompute ? `${mem.savingsFactor.toFixed(1)}×` : '1.0×'})
            </strong>
          </div>
        </div>
      }
      controls={
        <>
          <div class="sim-row">
            <Toggle label={t.presets.naive} on={M === 1} onChange={() => setM(1)} />
            <Toggle label={t.presets.balanced} on={M === 4} onChange={() => setM(4)} />
            <Toggle
              label={t.presets.sweet}
              on={M === Math.min(24, 4 * K)}
              onChange={() => setM(Math.min(24, 4 * K))}
            />
            <Toggle
              label={t.recomputeLabel}
              on={recompute}
              onChange={() => setRecompute((v) => !v)}
            />
          </div>
          <Slider
            label={t.sliders.K}
            min={2}
            max={8}
            step={1}
            value={K}
            format={(v) => String(v)}
            onChange={setK}
          />
          <Slider
            label={t.sliders.M}
            min={1}
            max={24}
            step={1}
            value={M}
            format={(v) => String(v)}
            onChange={setM}
          />
        </>
      }
    />
  );
}
