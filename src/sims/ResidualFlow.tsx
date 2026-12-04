/**
 * Live figure 5.1a: The degradation problem, residual skip connections, and BatchNorm in motion.
 * Trains a plain deep network and its identical-initialisation residual twin side by side on two
 * interleaved spirals, rendering their 2D decision boundaries alongside per-block gradient norms
 * ‖dW₁‖ on a log scale. Driven by lesson <Step> elements via the step bus.
 */

import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import {
  DATA_SEED,
  MAX_STEPS,
  N_TOY,
  SEED,
  ToyResNet,
  buildTwins,
  gradientRatio,
  layerCount,
  makeSpirals,
  packPoints,
  type SpiralPoint,
} from '~/dl/residual';
import type { Lang } from '~/i18n';
import { motionAllowed } from '~/progress/settings';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { useFigureCanvas } from './core/canvas';
import { withAlpha } from './core/ink';
import SimShell, { Slider, Toggle, type TaskDef } from './core/SimShell';

export interface ResidualFlowProps {
  id: string;
  lang: Lang;
  depth?: number;
  residual?: boolean;
  batchNorm?: boolean;
  epochs?: number;
  seed?: number;
  tasks?: string[];
}

const DOMAIN = 1.15;
const GRID_N = 26;
const GRAD_MIN = 1e-5;
const GRAD_MAX = 1e5;

const COPY = {
  en: {
    aria: 'Interactive ResNet simulation comparing plain and residual deep networks on two spirals with per-layer gradient norms',
    plainTitle: 'Plain (no skip)',
    residTitle: 'Residual (+x skip)',
    skipHidden: 'Skip hidden — toggle on to compare',
    gradTitle: '‖dW₁‖ per block (log scale, ticks = step 0)',
    blockStart: 'Block 1 (input)',
    blockEnd: (d: number) => `Block ${d} (output)`,
    plainTag: 'Plain',
    residTag: 'Residual',
    fit: (pct: number) => `${pct}% fit`,
    play: 'Play',
    pause: 'Pause',
    step: 'Step',
    plus20: '+20 epochs',
    depthLabel: 'Depth (blocks)',
    depthFmt: (d: number) => `${d} (${layerCount(d)}L)`,
    residualToggle: 'Residual skip (+x)',
    bnToggle: 'BatchNorm',
    readout: {
      plainLoss: 'Plain loss',
      skipLoss: 'Residual loss',
      step: 'Epoch',
      ratio: 'Grad ratio g₁/g_D',
    },
    tasks: {
      degradation: 'Set depth ≥ 12 blocks and train at least 60 epochs — watch the plain network stall on its own training spirals.',
      'skip-fix': 'With Residual skip (+x) and BatchNorm on at depth ≥ 12, train until the residual twin reaches ≥ 95% fit.',
      batchnorm: 'Toggle BatchNorm off at depth ≥ 8 and advance at least 10 epochs — watch unnormalised activations destabilise.',
    } as Record<string, string>,
  },
  he: {
    aria: 'סימולציה אינטראקטיבית של ResNet המשווה רשת עמוקה רגילה מול תאומת שארית על שתי ספירלות עם נורמות גרדיאנט לפי שכבה',
    plainTitle: 'רגילה (ללא קיצור)',
    residTitle: 'שארית (קיצור ⁦+x⁩)',
    skipHidden: 'הקיצור מוסתר — הפעילו כדי להשוות',
    gradTitle: '⁦‖dW₁‖⁩ לכל בלוק (סקאלה לוגריתמית, קווים = צעד 0)',
    blockStart: 'בלוק 1 (קלט)',
    blockEnd: (d: number) => `בלוק ${d} (פלט)`,
    plainTag: 'רגילה',
    residTag: 'שארית',
    fit: (pct: number) => `${pct}% התאמה`,
    play: 'נגן',
    pause: 'השהה',
    step: 'צעד',
    plus20: '20+ אפוקים',
    depthLabel: 'עומק (בלוקים)',
    depthFmt: (d: number) => `${d} (${layerCount(d)} ש׳)`,
    residualToggle: 'חיבור שארית (⁦+x⁩)',
    bnToggle: 'נרמול אצווה (BN)',
    readout: {
      plainLoss: 'הפסד רגילה',
      skipLoss: 'הפסד שארית',
      step: 'אפוק',
      ratio: 'יחס גרדיאנט ⁦g₁/g_D⁩',
    },
    tasks: {
      degradation: 'קבעו עומק של לפחות 12 בלוקים ואמנו לפחות 60 אפוקים — צפו ברשת הרגילה נתקעת על ספירלות האימון שלה.',
      'skip-fix': 'עם חיבור שארית (⁦+x⁩) ונרמול אצווה פעילים בעומק ≥ 12, אמנו עד שתאומת השארית מגיעה ל-⁦95%⁩ התאמה ומעלה.',
      batchnorm: 'כבו את נרמול האצווה (BN) בעומק ≥ 8 והתקדמו לפחות 10 אפוקים — צפו באקטיבציות הלא-מנורמלות מתערערות.',
    } as Record<string, string>,
  },
};

interface SimState {
  depth: number;
  residual: boolean;
  batchNorm: boolean;
  steps: number;
  plain: ToyResNet;
  resid: ToyResNet;
  initP: Float64Array;
  initR: Float64Array;
  plainLoss: number;
  residLoss: number;
  plainAcc: number;
  residAcc: number;
  ratioPlain: number;
  ratioResid: number;
}

function clampDepth(d: number): number {
  const even = Math.round(d / 2) * 2;
  return Math.max(2, Math.min(16, even));
}

function clampEpochs(e: number): number {
  return Math.max(0, Math.min(MAX_STEPS, Math.round(e)));
}

interface TwinSnapshot {
  plain: ToyResNet;
  resid: ToyResNet;
  initP: Float64Array;
  initR: Float64Array;
}

type TrajectoryCache = Map<string, Map<number, TwinSnapshot>>;

const CHECKPOINT_STRIDE = 20;

function buildGrid(): Float64Array {
  const g = new Float64Array(GRID_N * GRID_N * 2);
  for (let r = 0; r < GRID_N; r++) {
    for (let c = 0; c < GRID_N; c++) {
      const k = r * GRID_N + c;
      g[2 * k] = -DOMAIN + ((c + 0.5) / GRID_N) * 2 * DOMAIN;
      g[2 * k + 1] = DOMAIN - ((r + 0.5) / GRID_N) * 2 * DOMAIN;
    }
  }
  return g;
}

function buildState(
  depth: number,
  residual: boolean,
  batchNorm: boolean,
  seed: number,
  X: Float64Array,
  labels: Uint8Array,
  fastForward = 0,
  cache?: TrajectoryCache,
): SimState {
  const d = clampDepth(depth);
  const target = clampEpochs(fastForward);
  const key = `${d}:${batchNorm ? 1 : 0}:${seed}`;

  let plain: ToyResNet;
  let resid: ToyResNet;
  let initP: Float64Array;
  let initR: Float64Array;

  let traj = cache?.get(key);
  if (!traj) {
    const twins = buildTwins(d, seed, batchNorm);
    twins.plain.computeGrads(X, labels);
    twins.resid.computeGrads(X, labels);
    initP = twins.plain.gradNorms.slice();
    initR = twins.resid.gradNorms.slice();
    traj = new Map([[0, { plain: twins.plain, resid: twins.resid, initP, initR }]]);
    cache?.set(key, traj);
  }

  const exact = traj.get(target);
  if (exact) {
    plain = exact.plain.clone();
    resid = exact.resid.clone();
    initP = exact.initP;
    initR = exact.initR;
  } else {
    let bestEpoch = 0;
    for (const ep of traj.keys()) {
      if (ep < target && ep > bestEpoch) bestEpoch = ep;
    }
    const base = traj.get(bestEpoch)!;
    plain = base.plain.clone();
    resid = base.resid.clone();
    initP = base.initP;
    initR = base.initR;

    for (let s = bestEpoch + 1; s <= target; s++) {
      plain.step(X, labels);
      resid.step(X, labels);
      if (s % CHECKPOINT_STRIDE === 0 || s === target) {
        traj.set(s, { plain: plain.clone(), resid: resid.clone(), initP, initR });
      }
    }
  }

  return {
    depth: d,
    residual,
    batchNorm,
    steps: target,
    plain,
    resid,
    initP,
    initR,
    plainLoss: plain.loss,
    residLoss: resid.loss,
    plainAcc: plain.acc,
    residAcc: resid.acc,
    ratioPlain: gradientRatio(plain.gradNorms),
    ratioResid: gradientRatio(resid.gradNorms),
  };
}

function fmtLoss(v: number): string {
  if (!Number.isFinite(v)) return '∞';
  if (v < 0.001) return v.toExponential(1);
  return v.toFixed(3);
}

function fmtRatio(v: number): string {
  if (!Number.isFinite(v)) return '∞';
  if (v >= 1000) return `${(v / 1000).toFixed(1)}k×`;
  if (v >= 10) return `${Math.round(v)}×`;
  return `${v.toFixed(1)}×`;
}

export default function ResidualFlow(p: ResidualFlowProps) {
  const t = COPY[p.lang];
  const seed = p.seed ?? SEED;
  const initDepth = clampDepth(p.depth ?? 16);
  const initResidual = p.residual ?? true;
  const initBn = p.batchNorm ?? true;
  const initEpochs = p.epochs ?? 0;

  const data = useMemo(() => {
    const pts: SpiralPoint[] = makeSpirals(N_TOY, DATA_SEED);
    const { X, labels } = packPoints(pts);
    const gridX = buildGrid();
    return { pts, X, labels, gridX };
  }, []);

  const cacheRef = useRef<TrajectoryCache>(new Map());
  const [sim, setSim] = useState<SimState>(() =>
    buildState(initDepth, initResidual, initBn, seed, data.X, data.labels, initEpochs, cacheRef.current),
  );
  const [playing, setPlaying] = useState(false);

  const simRef = useRef(sim);
  simRef.current = sim;
  const playingRef = useRef(playing);
  playingRef.current = playing;
  const lastTickRef = useRef(0);

  const advance = (count: number) => {
    setSim((cur) => {
      if (cur.steps >= MAX_STEPS) return cur;
      const run = Math.min(count, MAX_STEPS - cur.steps);
      for (let i = 0; i < run; i++) {
        cur.plain.step(data.X, data.labels);
        cur.resid.step(data.X, data.labels);
      }
      const nextSteps = cur.steps + run;
      return {
        ...cur,
        steps: nextSteps,
        plainLoss: cur.plain.loss,
        residLoss: cur.resid.loss,
        plainAcc: cur.plain.acc,
        residAcc: cur.resid.acc,
        ratioPlain: gradientRatio(cur.plain.gradNorms),
        ratioResid: gradientRatio(cur.resid.gradNorms),
      };
    });
  };

  // Stop autoplay at MAX_STEPS and record learning tasks
  useEffect(() => {
    if (sim.steps >= MAX_STEPS && playing) setPlaying(false);
    if (sim.depth >= 12 && sim.steps >= 60 && sim.plainLoss > 0.2) {
      markTask(`${p.id}:degradation`);
    }
    if (sim.residual && sim.batchNorm && sim.depth >= 12 && sim.residAcc >= 0.95 && sim.steps > 0) {
      markTask(`${p.id}:skip-fix`);
    }
    if (!sim.batchNorm && sim.depth >= 8 && sim.steps >= 10) {
      markTask(`${p.id}:batchnorm`);
    }
  }, [sim.depth, sim.steps, sim.plainLoss, sim.residual, sim.batchNorm, sim.residAcc, playing, p.id]);

  const { canvasRef, invalidate } = useFigureCanvas(
    ({ ctx, view, palette, t: now }) => {
      if (playingRef.current && now - lastTickRef.current >= 0.06) {
        lastTickRef.current = now;
        advance(simRef.current.depth >= 12 ? 2 : 4);
      }

      const s = simRef.current;
      const W = view.w;
      const H = view.h;
      const pad = 10;
      const gap = 10;

      ctx.fillStyle = palette.paper;
      ctx.fillRect(0, 0, W, H);

      // Layout: top 57% holds the two spiral decision surfaces side by side; bottom 43% holds log gradient bars
      const topH = Math.floor((H - 2 * pad - gap) * 0.57);
      const botY = pad + topH + gap;
      const botH = H - botY - pad;
      const panelW = Math.floor((W - 2 * pad - gap) / 2);

      const drawSurface = (
        x0: number,
        y0: number,
        pw: number,
        ph: number,
        net: ToyResNet,
        title: string,
        dimmed: boolean,
        accentBorder: boolean,
      ) => {
        ctx.save();
        ctx.fillStyle = palette.paper2;
        ctx.fillRect(x0, y0, pw, ph);

        const headerH = 20;
        const footerH = 18;
        const innerPad = 6;
        const availW = pw - 2 * innerPad;
        const availH = ph - headerH - footerH - innerPad;
        const side = Math.max(20, Math.min(availW, availH));
        const ox = x0 + (pw - side) / 2;
        const oy = y0 + headerH + (availH - side) / 2;

        // Decision heatmap
        const logits = net.logitsFor(data.gridX, GRID_N * GRID_N);
        const cell = side / GRID_N;
        for (let r = 0; r < GRID_N; r++) {
          for (let c = 0; c < GRID_N; c++) {
            const k = r * GRID_N + c;
            const diff = Math.max(-30, Math.min(30, logits[2 * k] - logits[2 * k + 1]));
            const p1 = 1 / (1 + Math.exp(diff));
            const alpha = (0.08 + 0.28 * Math.abs(p1 - 0.5) * 2) * (dimmed ? 0.35 : 1);
            ctx.fillStyle = withAlpha(p1 >= 0.5 ? palette.hot : palette.cold, alpha);
            ctx.fillRect(ox + c * cell, oy + r * cell, Math.ceil(cell), Math.ceil(cell));
          }
        }

        // Frame around plot
        ctx.strokeStyle = palette.rule;
        ctx.lineWidth = 1;
        ctx.strokeRect(ox, oy, side, side);

        // Spiral training points: colour + shape (circle = class 0, square = class 1)
        const rPt = Math.max(2.3, side * 0.02);
        for (const pt of data.pts) {
          const sx = ox + ((pt.x + DOMAIN) / (2 * DOMAIN)) * side;
          const sy = oy + side - ((pt.y + DOMAIN) / (2 * DOMAIN)) * side;
          ctx.fillStyle = pt.label === 0 ? palette.cold : palette.hot;
          ctx.globalAlpha = dimmed ? 0.35 : 0.95;
          ctx.beginPath();
          if (pt.label === 0) {
            ctx.arc(sx, sy, rPt, 0, Math.PI * 2);
          } else {
            ctx.rect(sx - rPt * 0.9, sy - rPt * 0.9, rPt * 1.8, rPt * 1.8);
          }
          ctx.fill();
          ctx.strokeStyle = palette.paper;
          ctx.lineWidth = 0.7;
          ctx.stroke();
        }
        ctx.globalAlpha = 1;

        // Panel border
        ctx.strokeStyle = accentBorder ? palette.accent : palette.rule;
        ctx.lineWidth = accentBorder ? 1.6 : 1;
        ctx.strokeRect(x0 + 0.5, y0 + 0.5, pw - 1, ph - 1);

        // Header & footer text
        ctx.font = `600 11px ${palette.fontUi}`;
        ctx.fillStyle = accentBorder ? palette.accent : palette.ink;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(title, x0 + pw / 2, y0 + headerH / 2 + 1);

        ctx.font = `500 11px ${palette.fontUi}`;
        ctx.fillStyle = palette.ink2;
        const pct = Math.round(net.acc * 100);
        const foot = dimmed ? t.skipHidden : `${t.fit(pct)} · L=${fmtLoss(net.loss)}`;
        ctx.fillText(foot, x0 + pw / 2, y0 + ph - footerH / 2);
        ctx.restore();
      };

      drawSurface(pad, pad, panelW, topH, s.plain, t.plainTitle, false, !s.residual);
      drawSurface(pad + panelW + gap, pad, panelW, topH, s.resid, t.residTitle, !s.residual, s.residual);

      // Bottom panel: per-block gradient norm bar chart (log scale)
      ctx.save();
      ctx.fillStyle = palette.paper2;
      ctx.fillRect(pad, botY, W - 2 * pad, botH);
      ctx.strokeStyle = palette.rule;
      ctx.lineWidth = 1;
      ctx.strokeRect(pad + 0.5, botY + 0.5, W - 2 * pad - 1, botH - 1);

      const gLeft = pad + 42;
      const gRight = W - pad - 10;
      const gTop = botY + 24;
      const gBot = botY + botH - 22;
      const L10 = Math.log10;
      const logMin = L10(GRAD_MIN);
      const logMax = L10(GRAD_MAX);
      const yOf = (v: number) => {
        const clamped = Number.isFinite(v) ? Math.min(GRAD_MAX, Math.max(GRAD_MIN, v)) : GRAD_MAX;
        const frac = (L10(clamped) - logMin) / (logMax - logMin);
        return gBot - frac * (gBot - gTop);
      };

      // Title
      ctx.font = `600 11px ${palette.fontUi}`;
      ctx.fillStyle = palette.ink;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(t.gradTitle, pad + 8, botY + 6);

      // Grid lines & ticks
      ctx.strokeStyle = palette.rule;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(gLeft, gTop);
      ctx.lineTo(gLeft, gBot);
      ctx.lineTo(gRight, gBot);
      ctx.stroke();

      ctx.font = `10px ${palette.fontUi}`;
      ctx.fillStyle = palette.ink3;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (const exp of [-4, -2, 0, 2, 4]) {
        const y = yOf(10 ** exp);
        ctx.fillText(`1e${exp}`, gLeft - 4, y);
        ctx.strokeStyle = withAlpha(palette.rule, 0.55);
        ctx.beginPath();
        ctx.moveTo(gLeft, y);
        ctx.lineTo(gRight, y);
        ctx.stroke();
      }

      // Paired bars per block (Block 1 on left -> Block D on right)
      const D = s.depth;
      const slot = (gRight - gLeft) / D;
      const bw = Math.max(2, Math.min(12, slot * (s.residual ? 0.36 : 0.55)));
      for (let d = 0; d < D; d++) {
        const cx = gLeft + (d + 0.5) * slot;
        const vp = s.plain.gradNorms[d];
        const vr = s.resid.gradNorms[d];

        // Plain bar
        const xp = s.residual ? cx - bw - 1 : cx - bw / 2;
        const yp = yOf(vp);
        ctx.fillStyle = withAlpha(palette.ink2, 0.55);
        ctx.fillRect(xp, yp, bw, Math.max(1, gBot - yp));
        if (s.steps > 0) {
          ctx.fillStyle = palette.ink;
          ctx.fillRect(xp - 1, yOf(s.initP[d]) - 1, bw + 2, 2);
        }

        // Residual bar (when residual comparison is active)
        if (s.residual) {
          const xr = cx + 1;
          const yr = yOf(vr);
          ctx.fillStyle = palette.accent;
          ctx.fillRect(xr, yr, bw, Math.max(1, gBot - yr));
          if (s.steps > 0) {
            ctx.fillStyle = palette.ink;
            ctx.fillRect(xr - 1, yOf(s.initR[d]) - 1, bw + 2, 2);
          }
        }
      }

      // Axis labels & legend
      ctx.font = `10px ${palette.fontUi}`;
      ctx.fillStyle = palette.ink2;
      ctx.textBaseline = 'bottom';
      ctx.textAlign = 'left';
      ctx.fillText(t.blockStart, gLeft, botY + botH - 4);
      ctx.textAlign = 'right';
      ctx.fillText(t.blockEnd(D), gRight, botY + botH - 4);

      // Compact legend (top right of bar chart)
      const legY = botY + 7;
      ctx.textBaseline = 'top';
      ctx.font = `600 10px ${palette.fontUi}`;
      if (s.residual) {
        const rTextW = ctx.measureText(t.residTag).width;
        const pTextW = ctx.measureText(t.plainTag).width;
        const rx = gRight - rTextW;
        ctx.fillStyle = palette.accent;
        ctx.fillRect(rx - 12, legY + 1, 9, 8);
        ctx.textAlign = 'left';
        ctx.fillText(t.residTag, rx, legY);

        const px = rx - 20 - pTextW;
        ctx.fillStyle = withAlpha(palette.ink2, 0.65);
        ctx.fillRect(px - 12, legY + 1, 9, 8);
        ctx.fillStyle = palette.ink2;
        ctx.fillText(t.plainTag, px, legY);
      } else {
        const pTextW = ctx.measureText(t.plainTag).width;
        const px = gRight - pTextW;
        ctx.fillStyle = withAlpha(palette.ink2, 0.65);
        ctx.fillRect(px - 12, legY + 1, 9, 8);
        ctx.fillStyle = palette.ink2;
        ctx.textAlign = 'left';
        ctx.fillText(t.plainTag, px, legY);
      }

      ctx.restore();
    },
    { worldWidth: 10, worldHeight: 9.4, animate: playing },
  );

  useEffect(() => {
    invalidate();
  }, [sim, invalidate]);

  useEffect(
    () =>
      subscribeSteps(p.id, (st) => {
        setPlaying(false);
        const cur = simRef.current;
        const depth = typeof st.depth === 'number' ? clampDepth(st.depth) : cur.depth;
        const residual = typeof st.residual === 'boolean' ? st.residual : cur.residual;
        const batchNorm = typeof st.batchNorm === 'boolean' ? st.batchNorm : cur.batchNorm;
        const epochs = typeof st.epochs === 'number' ? clampEpochs(st.epochs) : 0;
        if (cur.depth === depth && cur.batchNorm === batchNorm && cur.steps === epochs) {
          if (cur.residual !== residual) {
            const next = { ...cur, residual };
            simRef.current = next;
            setSim(next);
          }
        } else {
          const next = buildState(depth, residual, batchNorm, seed, data.X, data.labels, epochs, cacheRef.current);
          simRef.current = next;
          setSim(next);
        }
        if (st.play === true && motionAllowed()) {
          lastTickRef.current = 0;
          setPlaying(true);
        }
      }),
    [p.id, seed, data.X, data.labels],
  );

  const rebuild = (nextDepth: number, nextRes: boolean, nextBn: boolean, epochs = 0) => {
    setPlaying(false);
    setSim(buildState(nextDepth, nextRes, nextBn, seed, data.X, data.labels, epochs, cacheRef.current));
  };

  const reset = () => rebuild(initDepth, initResidual, initBn, initEpochs);

  const togglePlay = () => {
    if (!playing && !motionAllowed()) {
      advance(10);
      return;
    }
    if (sim.steps >= MAX_STEPS) {
      rebuild(sim.depth, sim.residual, sim.batchNorm, 0);
      if (motionAllowed()) {
        lastTickRef.current = 0;
        setPlaying(true);
      }
      return;
    }
    lastTickRef.current = 0;
    setPlaying((v) => !v);
  };

  const taskDefs: TaskDef[] = (p.tasks ?? [])
    .filter((id) => id in t.tasks)
    .map((id) => ({ id, label: t.tasks[id] }));

  return (
    <SimShell
      fig={p.id}
      lang={p.lang}
      label={t.aria}
      canvasRef={canvasRef}
      aspect={1.06}
      onReset={reset}
      tasks={taskDefs}
      live={`Depth ${sim.depth} blocks (${layerCount(sim.depth)} layers), epoch ${sim.steps}: plain loss ${fmtLoss(sim.plainLoss)}, residual loss ${fmtLoss(sim.residLoss)}`}
      readout={
        <div class="sim-stats">
          <div class="stat">
            <span>{t.readout.plainLoss}</span>
            <strong class="q" data-testid="res-plain-loss">
              {fmtLoss(sim.plainLoss)}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.skipLoss}</span>
            <strong class="q" data-testid="res-skip-loss">
              {fmtLoss(sim.residLoss)}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.step}</span>
            <strong class="q" data-testid="res-epoch">
              {sim.steps} / {MAX_STEPS}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.ratio}</span>
            <strong class="q">
              {fmtRatio(sim.ratioPlain)} / {fmtRatio(sim.ratioResid)}
            </strong>
          </div>
        </div>
      }
      controls={
        <>
          <Slider
            label={t.depthLabel}
            value={sim.depth}
            min={2}
            max={16}
            step={2}
            format={t.depthFmt}
            onChange={(d) => rebuild(d, sim.residual, sim.batchNorm, 0)}
          />
          <div class="sim-row">
            <Toggle
              label={t.residualToggle}
              on={sim.residual}
              onChange={(on) => setSim((cur) => ({ ...cur, residual: on }))}
            />
            <Toggle
              label={t.bnToggle}
              on={sim.batchNorm}
              onChange={(on) => rebuild(sim.depth, sim.residual, on, 0)}
            />
          </div>
          <div class="sim-row">
            <button type="button" class="btn primary" onClick={togglePlay}>
              {playing ? t.pause : t.play}
            </button>
            <button
              type="button"
              class="btn"
              onClick={() => {
                setPlaying(false);
                advance(motionAllowed() ? 1 : 10);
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
              {t.plus20}
            </button>
          </div>
        </>
      }
    />
  );
}
