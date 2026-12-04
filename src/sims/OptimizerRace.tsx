/**
 * Live figure 2.1a: Optimizer race across 2D loss surfaces (Ravine, Rosenbrock, Saddle).
 * Runs SGD, Momentum, RMSProp, and Adam simultaneously from a shared start point (click anywhere
 * on the heatmap to relocate the start), with distinct colours, marker shapes (circle, square,
 * triangle, diamond), dash patterns, and labels so meaning is never colour-only.
 * Driven by lesson <Step> elements via the step bus.
 */

import { useEffect, useRef, useState } from 'preact/hooks';
import {
  OPTIMIZER_ORDER,
  SURFACES,
  createRunner,
  stepRunner,
  type OptimizerId,
  type OptimizerRunner,
  type SurfaceId,
} from '~/dl/toolkit';
import type { Lang } from '~/i18n';
import { motionAllowed } from '~/progress/settings';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { useFigureCanvas } from './core/canvas';
import { mix, withAlpha } from './core/ink';
import SimShell, { Slider, Toggle, type TaskDef } from './core/SimShell';

export interface OptimizerRaceProps {
  id: string;
  lang: Lang;
  surface?: SurfaceId;
  lr?: number;
  steps?: number;
  tasks?: string[];
}

const OPT_STYLE: Record<
  OptimizerId,
  { color: string; short: string; dash: number[]; shape: 'circle' | 'square' | 'triangle' | 'diamond' }
> = {
  sgd: { color: '#d81b60', short: 'S', dash: [4, 3], shape: 'circle' },
  momentum: { color: '#d97706', short: 'M', dash: [8, 3], shape: 'square' },
  rmsprop: { color: '#059669', short: 'R', dash: [6, 2, 2, 2], shape: 'triangle' },
  adam: { color: '#6d4aff', short: 'A', dash: [], shape: 'diamond' },
};

const COPY = {
  en: {
    aria: 'Interactive 2D loss landscape comparing SGD, Momentum, RMSProp, and Adam trajectories',
    surfaces: {
      ravine: 'Ravine (0.5x² + 12y²)',
      rosenbrock: 'Rosenbrock valley',
      saddle: 'Saddle',
    } as Record<SurfaceId, string>,
    optNames: {
      sgd: 'SGD',
      momentum: 'Momentum',
      rmsprop: 'RMSProp',
      adam: 'Adam',
    } as Record<OptimizerId, string>,
    play: 'Play',
    pause: 'Pause',
    step: 'Step',
    step20: '+20 steps',
    lr: 'Learning rate η',
    diverged: 'diverged',
    readout: {
      step: 'Step',
      adam: 'Adam loss',
      sgd: 'SGD loss',
      mom: 'Momentum',
      rms: 'RMSProp',
    },
    hint: 'Click anywhere on the surface to drop a new starting point.',
    tasks: {
      ravine: 'On Ravine, run at least 20 steps until Adam drops below 0.10 while SGD zig-zags.',
      rosenbrock: 'Switch to Rosenbrock valley and step until Adam reaches loss below 0.20.',
      'high-lr': 'On Ravine, raise η ≥ 0.10 and step so plain SGD diverges while Adam stays stable.',
    } as Record<string, string>,
  },
  he: {
    aria: 'מרוץ אופטימיזטורים דו-ממדי המשווה בין SGD, תנע, RMSProp ו-Adam על משטחי הפסד',
    surfaces: {
      ravine: 'נקיק (⁦0.5x² + 12y²⁩)',
      rosenbrock: 'עמק רוזנברוק',
      saddle: 'נקודת אוכף',
    } as Record<SurfaceId, string>,
    optNames: {
      sgd: 'SGD',
      momentum: 'תנע',
      rmsprop: 'RMSProp',
      adam: 'Adam',
    } as Record<OptimizerId, string>,
    play: 'נגן',
    pause: 'השהה',
    step: 'צעד',
    step20: '+20 צעדים',
    lr: 'קצב למידה ⁦η⁩',
    diverged: 'התבדר',
    readout: {
      step: 'צעד',
      adam: 'הפסד ⁦Adam⁩',
      sgd: 'הפסד ⁦SGD⁩',
      mom: 'תנע',
      rms: '⁦RMSProp⁩',
    },
    hint: 'לחצו בכל מקום על המשטח כדי לבחור נקודת התחלה חדשה.',
    tasks: {
      ravine: 'בנקיק, הריצו לפחות 20 צעדים עד שהפסד ⁦Adam⁩ יורד מתחת ל-⁦0.10⁩ בזמן ש-⁦SGD⁩ מזגזג.',
      rosenbrock: 'עברו לעמק רוזנברוק והריצו עד ש-⁦Adam⁩ מגיע להפסד מתחת ל-⁦0.20⁩.',
      'high-lr': 'בנקיק, העלו את ⁦η ≥ 0.10⁩ והריצו כדי לראות את ⁦SGD⁩ מתבדר בזמן ש-⁦Adam⁩ נשאר יציב.',
    } as Record<string, string>,
  },
};

interface SimState {
  surface: SurfaceId;
  lr: number;
  start: [number, number];
  step: number;
  runners: Record<OptimizerId, OptimizerRunner>;
}

function buildState(surface: SurfaceId, lr?: number, steps = 0, start?: [number, number]): SimState {
  const spec = SURFACES[surface];
  const usedLr = lr ?? spec.defaultLr;
  const usedStart: [number, number] = start ? [start[0], start[1]] : [spec.start[0], spec.start[1]];
  const runners = {} as Record<OptimizerId, OptimizerRunner>;
  for (const id of OPTIMIZER_ORDER) {
    let r = createRunner(id, surface, usedStart);
    for (let k = 0; k < steps; k++) r = stepRunner(r, surface, usedLr);
    runners[id] = r;
  }
  return { surface, lr: usedLr, start: usedStart, step: steps, runners };
}

function formatLoss(r: OptimizerRunner, divergedLabel: string): string {
  if (r.diverged || !Number.isFinite(r.loss) || r.loss > 1e5) return divergedLabel;
  if (Math.abs(r.loss) < 0.001 && r.loss !== 0) return r.loss.toExponential(1);
  return r.loss.toFixed(3);
}

function drawMarker(
  ctx: CanvasRenderingContext2D,
  shape: 'circle' | 'square' | 'triangle' | 'diamond',
  x: number,
  y: number,
  r: number,
  fill: string,
  stroke: string,
) {
  ctx.save();
  ctx.fillStyle = fill;
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  if (shape === 'circle') {
    ctx.arc(x, y, r, 0, Math.PI * 2);
  } else if (shape === 'square') {
    ctx.rect(x - r, y - r, 2 * r, 2 * r);
  } else if (shape === 'triangle') {
    ctx.moveTo(x, y - r * 1.2);
    ctx.lineTo(x + r * 1.1, y + r * 0.9);
    ctx.lineTo(x - r * 1.1, y + r * 0.9);
    ctx.closePath();
  } else {
    ctx.moveTo(x, y - r * 1.25);
    ctx.lineTo(x + r * 1.15, y);
    ctx.lineTo(x, y + r * 1.25);
    ctx.lineTo(x - r * 1.15, y);
    ctx.closePath();
  }
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

export default function OptimizerRace(p: OptimizerRaceProps) {
  const t = COPY[p.lang];
  const initSurface: SurfaceId = p.surface ?? 'ravine';
  const initLr = p.lr ?? SURFACES[initSurface].defaultLr;
  const initSteps = p.steps ?? 0;

  const [sim, setSim] = useState<SimState>(() => buildState(initSurface, initLr, initSteps));
  const [playing, setPlaying] = useState(false);

  const simRef = useRef(sim);
  simRef.current = sim;
  const playingRef = useRef(playing);
  playingRef.current = playing;
  const lastStepTimeRef = useRef(0);

  // Offscreen heatmap cache keyed by surface + theme + canvas css size
  const heatCacheRef = useRef<{ key: string; canvas: HTMLCanvasElement } | null>(null);

  const advance = (count: number) => {
    setSim((cur) => {
      const runners = { ...cur.runners };
      for (const id of OPTIMIZER_ORDER) {
        let r = cur.runners[id];
        for (let k = 0; k < count; k++) r = stepRunner(r, cur.surface, cur.lr);
        runners[id] = r;
      }
      return { ...cur, step: cur.step + count, runners };
    });
  };

  // Track task completions
  useEffect(() => {
    if (sim.surface === 'ravine' && sim.step >= 20 && !sim.runners.adam.diverged && sim.runners.adam.loss < 0.1) {
      markTask(`${p.id}:ravine`);
    }
    if (sim.surface === 'rosenbrock' && sim.step >= 20 && !sim.runners.adam.diverged && sim.runners.adam.loss < 0.2) {
      markTask(`${p.id}:rosenbrock`);
    }
    if (sim.surface === 'ravine' && sim.lr >= 0.1 && sim.runners.sgd.diverged && !sim.runners.adam.diverged) {
      markTask(`${p.id}:high-lr`);
    }
  }, [sim, p.id]);

  const pad = 22;
  const geom = (surface: SurfaceId, w: number, h: number) => {
    const [xmin, xmax, ymin, ymax] = SURFACES[surface].domain;
    return {
      toSx: (x: number) => pad + ((x - xmin) / (xmax - xmin)) * (w - 2 * pad),
      toSy: (y: number) => h - pad - ((y - ymin) / (ymax - ymin)) * (h - 2 * pad),
      toWx: (sx: number) => xmin + ((sx - pad) / (w - 2 * pad)) * (xmax - xmin),
      toWy: (sy: number) => ymin + ((h - pad - sy) / (h - 2 * pad)) * (ymax - ymin),
    };
  };

  const { canvasRef, invalidate, viewRef } = useFigureCanvas(
    ({ ctx, view, palette, t: now }) => {
      if (playingRef.current && now - lastStepTimeRef.current >= 0.08) {
        lastStepTimeRef.current = now;
        advance(2);
      }
      const s = simRef.current;
      const spec = SURFACES[s.surface];
      const { toSx, toSy, toWx, toWy } = geom(s.surface, view.w, view.h);

      const cw = Math.max(1, Math.round(view.w));
      const ch = Math.max(1, Math.round(view.h));
      const cacheKey = `${s.surface}|${palette.paper}|${palette.accent}|${palette.rule}|${cw}x${ch}`;

      if (!heatCacheRef.current || heatCacheRef.current.key !== cacheKey) {
        const off = document.createElement('canvas');
        off.width = cw;
        off.height = ch;
        const octx = off.getContext('2d');
        if (octx) {
          octx.fillStyle = palette.paper;
          octx.fillRect(0, 0, cw, ch);

          const cell = 3;
          const cols = Math.ceil((cw - 2 * pad) / cell);
          const rows = Math.ceil((ch - 2 * pad) / cell);
          const vals = new Float64Array(cols * rows);
          let lo = Infinity;
          let hi = -Infinity;
          const offset = s.surface === 'saddle' ? 1.0 : 0.0;
          for (let r = 0; r < rows; r++) {
            const wy = toWy(pad + (r + 0.5) * cell);
            for (let c = 0; c < cols; c++) {
              const wx = toWx(pad + (c + 0.5) * cell);
              const raw = spec.f(wx, wy);
              const v = Math.log1p(Math.max(0, raw + offset));
              vals[r * cols + c] = v;
              if (v < lo) lo = v;
              if (v > hi) hi = v;
            }
          }
          const span = hi > lo ? hi - lo : 1;
          const bands = 14;
          for (let r = 0; r < rows; r++) {
            for (let c = 0; c < cols; c++) {
              const norm = (vals[r * cols + c] - lo) / span;
              const band = Math.floor(norm * bands);
              const rightBand = c + 1 < cols ? Math.floor(((vals[r * cols + c + 1] - lo) / span) * bands) : band;
              const downBand = r + 1 < rows ? Math.floor(((vals[(r + 1) * cols + c] - lo) / span) * bands) : band;
              const isContour = band !== rightBand || band !== downBand;
              if (isContour) {
                octx.fillStyle = withAlpha(palette.ink3, 0.45);
              } else {
                octx.fillStyle = mix(palette.paper, palette.accent, 0.04 + 0.24 * norm);
              }
              octx.fillRect(pad + c * cell, pad + r * cell, cell, cell);
            }
          }
        }
        heatCacheRef.current = { key: cacheKey, canvas: off };
      }

      if (heatCacheRef.current) {
        ctx.drawImage(heatCacheRef.current.canvas, 0, 0, view.w, view.h);
      } else {
        ctx.fillStyle = palette.paper;
        ctx.fillRect(0, 0, view.w, view.h);
      }

      // Frame & coordinate axes
      ctx.strokeStyle = palette.rule;
      ctx.lineWidth = 1;
      ctx.strokeRect(pad, pad, view.w - 2 * pad, view.h - 2 * pad);

      const ox = toSx(0);
      const oy = toSy(0);
      ctx.save();
      ctx.strokeStyle = withAlpha(palette.ink3, 0.5);
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      if (oy >= pad && oy <= view.h - pad) {
        ctx.moveTo(pad, oy);
        ctx.lineTo(view.w - pad, oy);
      }
      if (ox >= pad && ox <= view.w - pad) {
        ctx.moveTo(ox, pad);
        ctx.lineTo(ox, view.h - pad);
      }
      ctx.stroke();
      ctx.restore();

      // Minimum markers (target bullseye) and optional saddle cross
      const drawMin = (pt: [number, number]) => {
        const [mx, my] = [toSx(pt[0]), toSy(pt[1])];
        ctx.save();
        ctx.strokeStyle = palette.ink;
        ctx.fillStyle = palette.paper;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(mx, my, 7, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = palette.ink;
        ctx.beginPath();
        ctx.arc(mx, my, 2.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      };
      drawMin(spec.min);
      if (spec.extraMin) drawMin(spec.extraMin);
      if (spec.saddle) {
        const [sx, sy] = [toSx(spec.saddle[0]), toSy(spec.saddle[1])];
        ctx.save();
        ctx.strokeStyle = palette.ink2;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.moveTo(sx - 5, sy - 5);
        ctx.lineTo(sx + 5, sy + 5);
        ctx.moveTo(sx + 5, sy - 5);
        ctx.lineTo(sx - 5, sy + 5);
        ctx.stroke();
        ctx.restore();
      }

      // Start marker
      const [stx, sty] = [toSx(s.start[0]), toSy(s.start[1])];
      ctx.save();
      ctx.strokeStyle = palette.ink;
      ctx.fillStyle = palette.paper;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(stx, sty, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();

      // Optimizer trails & shaped heads clipped inside plot frame
      ctx.save();
      ctx.beginPath();
      ctx.rect(pad, pad, view.w - 2 * pad, view.h - 2 * pad);
      ctx.clip();

      for (const id of OPTIMIZER_ORDER) {
        const r = s.runners[id];
        const st = OPT_STYLE[id];
        ctx.save();
        ctx.strokeStyle = st.color;
        ctx.lineWidth = id === 'adam' ? 2.6 : 2.0;
        ctx.lineJoin = 'round';
        ctx.lineCap = 'round';
        if (st.dash.length) ctx.setLineDash(st.dash);
        ctx.beginPath();
        for (let k = 0; k < r.path.length; k++) {
          const px = toSx(r.path[k][0]);
          const py = toSy(r.path[k][1]);
          if (k === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.restore();
      }

      for (const id of OPTIMIZER_ORDER) {
        const r = s.runners[id];
        if (r.diverged) continue;
        const st = OPT_STYLE[id];
        const hx = toSx(r.pos[0]);
        const hy = toSy(r.pos[1]);
        drawMarker(ctx, st.shape, hx, hy, 5.5, st.color, palette.paper);

        // Short letter tag next to head so every marker is readable without colour
        ctx.save();
        ctx.font = `700 10px ${palette.fontUi}`;
        ctx.fillStyle = palette.ink;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'bottom';
        ctx.fillText(st.short, hx + 7, hy - 4);
        ctx.restore();
      }
      ctx.restore();

      // Compact in-canvas legend with shapes (top-left, LTR)
      ctx.save();
      const lx = pad + 8;
      let ly = pad + 14;
      const boxW = 94;
      const boxH = OPTIMIZER_ORDER.length * 16 + 8;
      ctx.fillStyle = withAlpha(palette.paper, 0.86);
      ctx.strokeStyle = palette.rule;
      ctx.lineWidth = 1;
      ctx.fillRect(lx - 6, ly - 10, boxW, boxH);
      ctx.strokeRect(lx - 6, ly - 10, boxW, boxH);

      ctx.font = `600 11px ${palette.fontUi}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      for (const id of OPTIMIZER_ORDER) {
        const st = OPT_STYLE[id];
        drawMarker(ctx, st.shape, lx + 4, ly, 4.2, st.color, palette.paper);
        ctx.fillStyle = palette.ink;
        ctx.fillText(`${st.short} · ${t.optNames[id]}`, lx + 14, ly);
        ly += 16;
      }
      ctx.restore();
    },
    { worldWidth: 7, worldHeight: 5.2, animate: playing },
  );

  useEffect(() => {
    invalidate();
  }, [sim, invalidate]);

  useEffect(
    () =>
      subscribeSteps(p.id, (st) => {
        setPlaying(false);
        const surf: SurfaceId =
          st.surface === 'ravine' || st.surface === 'rosenbrock' || st.surface === 'saddle'
            ? st.surface
            : simRef.current.surface;
        const lr = typeof st.lr === 'number' ? st.lr : SURFACES[surf].defaultLr;
        const steps = typeof st.steps === 'number' ? st.steps : 0;
        const start =
          Array.isArray(st.start) && st.start.length === 2
            ? ([Number(st.start[0]), Number(st.start[1])] as [number, number])
            : undefined;
        setSim(buildState(surf, lr, steps, start));
        if (st.play === true && motionAllowed()) {
          lastStepTimeRef.current = 0;
          setPlaying(true);
        }
      }),
    [p.id],
  );

  const onPointerDown = (ev: PointerEvent) => {
    const el = canvasRef.current;
    const view = viewRef.current;
    if (!el || !view) return;
    const rect = el.getBoundingClientRect();
    const sx = ((ev.clientX - rect.left) / rect.width) * view.w;
    const sy = ((ev.clientY - rect.top) / rect.height) * view.h;
    if (sx < pad || sx > view.w - pad || sy < pad || sy > view.h - pad) return;
    const { toWx, toWy } = geom(sim.surface, view.w, view.h);
    setPlaying(false);
    setSim(buildState(sim.surface, sim.lr, 0, [toWx(sx), toWy(sy)]));
  };

  const switchSurface = (surface: SurfaceId) => {
    setPlaying(false);
    setSim(buildState(surface, SURFACES[surface].defaultLr, 0));
  };

  const reset = () => {
    setPlaying(false);
    setSim(buildState(initSurface, initLr, initSteps));
  };

  const togglePlay = () => {
    if (!playing && !motionAllowed()) {
      advance(1);
      return;
    }
    lastStepTimeRef.current = 0;
    setPlaying((v) => !v);
  };

  const [lrMin, lrMax, lrStep] = SURFACES[sim.surface].lrRange;
  const taskDefs: TaskDef[] = (p.tasks ?? [])
    .filter((id) => id in t.tasks)
    .map((id) => ({ id, label: t.tasks[id] }));

  return (
    <SimShell
      fig={p.id}
      lang={p.lang}
      label={t.aria}
      canvasRef={canvasRef}
      aspect={1.32}
      cursor="crosshair"
      onReset={reset}
      onPointerDown={onPointerDown}
      tasks={taskDefs}
      live={`${sim.surface}: step ${sim.step}, Adam loss ${formatLoss(sim.runners.adam, t.diverged)}, SGD loss ${formatLoss(sim.runners.sgd, t.diverged)}`}
      readout={
        <>
          <span>
            {t.readout.step}:{' '}
            <b class="q" data-testid="opt-step">
              {sim.step}
            </b>
          </span>
          <span>
            {t.readout.adam}:{' '}
            <b class="q" data-testid="opt-adam-loss">
              {formatLoss(sim.runners.adam, t.diverged)}
            </b>
          </span>
          <span>
            {t.readout.sgd}:{' '}
            <b class="q" data-testid="opt-sgd-loss">
              {formatLoss(sim.runners.sgd, t.diverged)}
            </b>
          </span>
          <span>
            {t.readout.mom}: <b class="q">{formatLoss(sim.runners.momentum, t.diverged)}</b>
          </span>
          <span>
            {t.readout.rms}: <b class="q">{formatLoss(sim.runners.rmsprop, t.diverged)}</b>
          </span>
        </>
      }
      controls={
        <>
          <div class="group">
            {(['ravine', 'rosenbrock', 'saddle'] as const).map((s) => (
              <Toggle key={s} label={t.surfaces[s]} on={sim.surface === s} onChange={() => switchSurface(s)} />
            ))}
          </div>
          <div class="group">
            <button type="button" class="btn primary" onClick={togglePlay}>
              {playing ? t.pause : t.play}
            </button>
            <button
              type="button"
              class="btn"
              onClick={() => {
                setPlaying(false);
                advance(1);
              }}
            >
              {t.step}
            </button>
            <button
              type="button"
              class="btn"
              onClick={() => {
                setPlaying(false);
                advance(20);
              }}
            >
              {t.step20}
            </button>
          </div>
          <Slider
            label={t.lr}
            value={sim.lr}
            min={lrMin}
            max={lrMax}
            step={lrStep}
            format={(v) => v.toFixed(3)}
            onChange={(lr) => {
              setPlaying(false);
              setSim((cur) => buildState(cur.surface, lr, 0, cur.start));
            }}
          />
          <p class="hint">{t.hint}</p>
        </>
      }
    />
  );
}
