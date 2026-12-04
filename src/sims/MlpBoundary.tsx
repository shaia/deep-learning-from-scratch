/**
 * Live figure 1.1a: 2-layer sigmoid MLP learning curved decision boundaries via backpropagation.
 * Toggle between XOR and Two-Moons, tune hidden width H (2..12) and learning rate η,
 * inspect the hidden-unit representation space (a1_0, a1_1), or enable Zero-init to witness
 * the hidden-layer symmetry trap. Driven by lesson <Step> elements via the step bus.
 */

import { useEffect, useRef, useState } from 'preact/hooks';
import {
  accuracy,
  bceLoss,
  cloneMlp,
  forward,
  initMlp,
  initZeroMlp,
  makeMoons,
  makeXor,
  sgdStepInPlace,
  sigmoid,
  type MlpParams,
  type Point,
} from '~/dl/mlp';
import type { Lang } from '~/i18n';
import { motionAllowed } from '~/progress/settings';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { useFigureCanvas } from './core/canvas';
import { withAlpha } from './core/ink';
import SimShell, { Slider, Toggle, type TaskDef } from './core/SimShell';

export type MlpMode = 'xor' | 'moons';
export type MlpView = 'input' | 'hidden';

export interface MlpBoundaryProps {
  id: string;
  lang: Lang;
  mode?: MlpMode;
  hidden?: number;
  lr?: number;
  epochs?: number;
  zeroInit?: boolean;
  view?: MlpView;
  seed?: number;
  tasks?: string[];
}

const DOMAIN: Record<MlpMode, [number, number, number, number]> = {
  xor: [-0.6, 1.6, -0.6, 1.6],
  moons: [-1.5, 2.5, -1.1, 1.6],
};
const HIDDEN_DOMAIN: [number, number, number, number] = [-0.1, 1.1, -0.1, 1.1];

const COPY = {
  en: {
    aria: 'Interactive 2-layer MLP decision boundary and hidden-space simulation on XOR and Two-Moons',
    modes: { xor: 'XOR', moons: 'Two-Moons' },
    play: 'Play',
    pause: 'Pause',
    step: 'Step (+10)',
    plus50: '+50 epochs',
    hiddenView: 'Hidden space',
    zeroInit: 'Zero init (symmetry trap)',
    hiddenSlider: 'Hidden units H',
    lrSlider: 'Learning rate η',
    readout: { loss: 'BCE loss', acc: 'Accuracy', epoch: 'Epoch', init: 'Init' },
    initKind: { random: 'Random', zero: 'Zero (tied)' },
    hiddenNote: (h: number) => `Projection: units 1–2 of ${h} (set H = 2 for exact cut)`,
    hiddenExact: 'Exact hidden space (a₁,₁, a₁,₂) — output boundary is straight',
    zeroBanner: 'Symmetry trap: all H hidden units stay identical',
    tasks: {
      xor: 'On XOR (random init), train until accuracy reaches 100%.',
      moons: 'Switch to Two-Moons and bend the boundary past 90% accuracy.',
      'zero-init': 'Turn on Zero init and run at least 50 epochs — watch all hidden units stay tied.',
    } as Record<string, string>,
  },
  he: {
    aria: 'סימולציה אינטראקטיבית של רשת רב-שכבתית (MLP): גבול החלטה ומרחב נסתר על XOR ושני סהרונים',
    modes: { xor: 'XOR', moons: 'שני סהרונים' },
    play: 'נגן',
    pause: 'השהה',
    step: 'צעד (+10)',
    plus50: '+50 אפוקים',
    hiddenView: 'מרחב נסתר',
    zeroInit: 'אתחול באפס (מלכודת סימטריה)',
    hiddenSlider: 'יחידות נסתרות ⁦H⁩',
    lrSlider: 'קצב למידה ⁦η⁩',
    readout: { loss: 'הפסד BCE', acc: 'דיוק', epoch: 'אפוק', init: 'אתחול' },
    initKind: { random: 'אקראי', zero: 'אפס (נעול)' },
    hiddenNote: (h: number) => `היטל יחידות 1–2 מתוך ${h} (קבעו H=2 לחיתוך מדויק)`,
    hiddenExact: 'מרחב נסתר מדויק ⁦(a₁,₁, a₁,₂)⁩ — גבול הפלט ישר',
    zeroBanner: 'מלכודת סימטריה: כל יחידות השכבה הנסתרת זהות',
    tasks: {
      xor: 'ב-⁦XOR⁩ (אתחול אקראי), אמנו עד שהדיוק מגיע ל-⁦100%⁩.',
      moons: 'עברו לשני סהרונים וכופפו את גבול ההחלטה מעבר ל-⁦90%⁩ דיוק.',
      'zero-init': 'הפעילו אתחול באפס והריצו לפחות 50 אפוקים — ראו שכל היחידות הנסתרות נשארות זהות.',
    } as Record<string, string>,
  },
};

interface SimState {
  mode: MlpMode;
  hidden: number;
  lr: number;
  zeroInit: boolean;
  view: MlpView;
  pts: Point[];
  params: MlpParams;
  epoch: number;
  loss: number;
  acc: number;
}

function clampHidden(h: number): number {
  return Math.max(2, Math.min(12, Math.round(h)));
}

function buildState(
  mode: MlpMode,
  hidden: number,
  lr: number,
  zeroInit: boolean,
  view: MlpView,
  seed: number,
  fastForwardEpochs = 0,
): SimState {
  const H = clampHidden(hidden);
  const pts = mode === 'xor' ? makeXor() : makeMoons(seed, 55, 0.11);
  const params = zeroInit ? initZeroMlp(H) : initMlp(H, seed + (mode === 'xor' ? 3 : 0), 1.0);
  const nSteps = Math.max(0, Math.round(fastForwardEpochs));
  for (let e = 0; e < nSteps; e++) {
    sgdStepInPlace(params, pts, lr);
  }
  return {
    mode,
    hidden: H,
    lr,
    zeroInit,
    view,
    pts,
    params,
    epoch: nSteps,
    loss: bceLoss(params, pts),
    acc: accuracy(params, pts),
  };
}

export default function MlpBoundary(p: MlpBoundaryProps) {
  const t = COPY[p.lang];
  const seed = p.seed ?? 7;
  const initMode: MlpMode = p.mode ?? 'xor';
  const initHidden = clampHidden(p.hidden ?? 4);
  const initLr = p.lr ?? 1.2;
  const initEpochs = p.epochs ?? 0;
  const initZero = p.zeroInit ?? false;
  const initView: MlpView = p.view ?? 'input';

  const [sim, setSim] = useState<SimState>(() =>
    buildState(initMode, initHidden, initLr, initZero, initView, seed, initEpochs),
  );
  const [playing, setPlaying] = useState(false);

  const simRef = useRef(sim);
  simRef.current = sim;
  const playingRef = useRef(playing);
  playingRef.current = playing;
  const lastStepTimeRef = useRef(0);

  const advance = (count: number) => {
    setSim((cur) => {
      const next = cloneMlp(cur.params);
      for (let i = 0; i < count; i++) {
        sgdStepInPlace(next, cur.pts, cur.lr);
      }
      return {
        ...cur,
        params: next,
        epoch: cur.epoch + count,
        loss: bceLoss(next, cur.pts),
        acc: accuracy(next, cur.pts),
      };
    });
  };

  // Track interactive task completions
  useEffect(() => {
    if (sim.mode === 'xor' && !sim.zeroInit && sim.acc === 1 && sim.epoch > 0) {
      markTask(`${p.id}:xor`);
    }
    if (sim.mode === 'moons' && !sim.zeroInit && sim.acc >= 0.9 && sim.epoch > 0) {
      markTask(`${p.id}:moons`);
    }
    if (sim.zeroInit && sim.epoch >= 50) {
      markTask(`${p.id}:zero-init`);
    }
  }, [sim.mode, sim.zeroInit, sim.acc, sim.epoch, p.id]);

  const pad = 28;
  const geom = (dom: [number, number, number, number], w: number, h: number) => {
    const [xmin, xmax, ymin, ymax] = dom;
    return {
      toSx: (x: number) => pad + ((x - xmin) / (xmax - xmin)) * (w - 2 * pad),
      toSy: (y: number) => h - pad - ((y - ymin) / (ymax - ymin)) * (h - 2 * pad),
      toWx: (sx: number) => xmin + ((sx - pad) / (w - 2 * pad)) * (xmax - xmin),
      toWy: (sy: number) => ymin + ((h - pad - sy) / (h - 2 * pad)) * (ymax - ymin),
    };
  };

  const { canvasRef, invalidate } = useFigureCanvas(
    ({ ctx, view, palette, t: now }) => {
      if (playingRef.current && now - lastStepTimeRef.current >= 0.08) {
        lastStepTimeRef.current = now;
        advance(12);
      }
      const s = simRef.current;
      const isHidden = s.view === 'hidden';
      const dom = isHidden ? HIDDEN_DOMAIN : DOMAIN[s.mode];
      const { toSx, toSy, toWx, toWy } = geom(dom, view.w, view.h);
      const pw = view.w - 2 * pad;
      const ph = view.h - 2 * pad;

      ctx.fillStyle = palette.paper;
      ctx.fillRect(0, 0, view.w, view.h);

      // Probability heatmap + 0.5 decision contour
      const drawSurface = !isHidden || s.hidden === 2;
      if (drawSurface) {
        const cols = 38;
        const rows = 32;
        const cw = pw / cols;
        const ch = ph / rows;
        const grid: number[][] = Array.from({ length: rows }, () => new Array<number>(cols));

        for (let r = 0; r < rows; r++) {
          const sy = pad + r * ch;
          const wy = toWy(sy + ch * 0.5);
          for (let c = 0; c < cols; c++) {
            const sx = pad + c * cw;
            const wx = toWx(sx + cw * 0.5);
            const prob = isHidden
              ? sigmoid(s.params.b2 + s.params.W2[0] * wx + s.params.W2[1] * wy)
              : forward(s.params, wx, wy).a2;
            grid[r][c] = prob;
            const conf = Math.abs(prob - 0.5) * 2;
            const alpha = 0.07 + 0.24 * conf;
            ctx.fillStyle = withAlpha(prob >= 0.5 ? palette.hot : palette.cold, alpha);
            ctx.fillRect(sx, sy, cw + 0.6, ch + 0.6);
          }
        }

        // Crisp a2 = 0.5 contour segments where neighbouring cells straddle 0.5
        ctx.save();
        ctx.strokeStyle = palette.accent;
        ctx.lineWidth = 2.4;
        ctx.lineCap = 'round';
        ctx.beginPath();
        for (let r = 0; r < rows - 1; r++) {
          for (let c = 0; c < cols - 1; c++) {
            const v00 = grid[r][c] - 0.5;
            const v10 = grid[r][c + 1] - 0.5;
            const v01 = grid[r + 1][c] - 0.5;
            const v11 = grid[r + 1][c + 1] - 0.5;
            const x0 = pad + (c + 0.5) * cw;
            const y0 = pad + (r + 0.5) * ch;
            const ptsCross: [number, number][] = [];
            const interp = (a: number, b: number) => a / (a - b);
            if ((v00 >= 0) !== (v10 >= 0)) ptsCross.push([x0 + interp(v00, v10) * cw, y0]);
            if ((v10 >= 0) !== (v11 >= 0)) ptsCross.push([x0 + cw, y0 + interp(v10, v11) * ch]);
            if ((v01 >= 0) !== (v11 >= 0)) ptsCross.push([x0 + interp(v01, v11) * cw, y0 + ch]);
            if ((v00 >= 0) !== (v01 >= 0)) ptsCross.push([x0, y0 + interp(v00, v01) * ch]);
            if (ptsCross.length >= 2) {
              ctx.moveTo(ptsCross[0][0], ptsCross[0][1]);
              ctx.lineTo(ptsCross[1][0], ptsCross[1][1]);
            }
          }
        }
        ctx.stroke();
        ctx.restore();
      }

      // Frame & coordinate axes
      ctx.strokeStyle = palette.rule;
      ctx.lineWidth = 1;
      ctx.strokeRect(pad, pad, pw, ph);

      if (isHidden) {
        // Draw unit square [0,1]x[0,1] for sigmoid hidden activations
        const ux0 = toSx(0);
        const ux1 = toSx(1);
        const uy0 = toSy(0);
        const uy1 = toSy(1);
        ctx.strokeStyle = palette.ink3;
        ctx.setLineDash([4, 4]);
        ctx.strokeRect(ux0, uy1, ux1 - ux0, uy0 - uy1);
        ctx.setLineDash([]);

        ctx.fillStyle = palette.ink2;
        ctx.font = `11px ${palette.fontUi}`;
        ctx.textAlign = 'center';
        ctx.fillText('a₁,₁ = 0', ux0, uy0 + 14);
        ctx.fillText('1', ux1, uy0 + 14);
        ctx.textAlign = 'right';
        ctx.fillText('0', ux0 - 5, uy0 + 4);
        ctx.fillText('1', ux0 - 5, uy1 + 4);
        ctx.textAlign = 'left';
      } else {
        const ox = toSx(0);
        const oy = toSy(0);
        ctx.strokeStyle = palette.ink3;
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
      }

      // Data points with +/- glyphs (never colour-only) and dark ring when misclassified
      const radius = s.mode === 'xor' ? 10 : 6;
      for (const pt of s.pts) {
        const cache = forward(s.params, pt.x0, pt.x1);
        const sx = isHidden ? toSx(cache.a1[0]) : toSx(pt.x0);
        const sy = isHidden ? toSy(cache.a1[1] ?? 0.5) : toSy(pt.x1);
        const ok = (cache.a2 >= 0.5 ? 1 : 0) === pt.y;

        ctx.beginPath();
        ctx.fillStyle = pt.y === 1 ? palette.hot : palette.cold;
        ctx.arc(sx, sy, radius, 0, Math.PI * 2);
        ctx.fill();

        // + for class 1, − for class 0
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = s.mode === 'xor' ? 1.8 : 1.4;
        ctx.lineCap = 'round';
        const g = radius * 0.48;
        ctx.beginPath();
        ctx.moveTo(sx - g, sy);
        ctx.lineTo(sx + g, sy);
        if (pt.y === 1) {
          ctx.moveTo(sx, sy - g);
          ctx.lineTo(sx, sy + g);
        }
        ctx.stroke();

        if (!ok) {
          ctx.beginPath();
          ctx.strokeStyle = palette.ink;
          ctx.lineWidth = 1.8;
          ctx.arc(sx, sy, radius + 3.2, 0, Math.PI * 2);
          ctx.stroke();
        }
      }

      // Context caption banner inside bottom margin when in hidden space or zero-init trap
      const banner = s.zeroInit
        ? t.zeroBanner
        : isHidden
          ? s.hidden === 2
            ? t.hiddenExact
            : t.hiddenNote(s.hidden)
          : '';
      if (banner) {
        ctx.fillStyle = palette.ink2;
        ctx.font = `600 11px ${palette.fontUi}`;
        ctx.textAlign = 'center';
        ctx.direction = p.lang === 'he' ? 'rtl' : 'ltr';
        ctx.fillText(banner, view.w / 2, view.h - 9);
      }
    },
    { worldWidth: 4, worldHeight: 3.4, animate: playing },
  );

  useEffect(() => {
    invalidate();
  }, [sim, invalidate]);

  // Step bus subscription: { mode, hidden, lr, epochs, zeroInit, view, play }
  useEffect(
    () =>
      subscribeSteps(p.id, (st) => {
        setPlaying(false);
        const mode: MlpMode = st.mode === 'moons' ? 'moons' : st.mode === 'xor' ? 'xor' : simRef.current.mode;
        const hidden = typeof st.hidden === 'number' ? clampHidden(st.hidden) : simRef.current.hidden;
        const lr = typeof st.lr === 'number' ? st.lr : simRef.current.lr;
        const zeroInit = typeof st.zeroInit === 'boolean' ? st.zeroInit : false;
        const view: MlpView = st.view === 'hidden' ? 'hidden' : 'input';
        const epochs = typeof st.epochs === 'number' ? st.epochs : 0;
        setSim(buildState(mode, hidden, lr, zeroInit, view, seed, epochs));
        if (st.play === true && motionAllowed()) {
          lastStepTimeRef.current = 0;
          setPlaying(true);
        }
      }),
    [p.id, seed],
  );

  const rebuild = (patch: Partial<{ mode: MlpMode; hidden: number; lr: number; zeroInit: boolean; view: MlpView }>) => {
    setPlaying(false);
    const cur = simRef.current;
    setSim(
      buildState(
        patch.mode ?? cur.mode,
        patch.hidden ?? cur.hidden,
        patch.lr ?? cur.lr,
        patch.zeroInit ?? cur.zeroInit,
        patch.view ?? cur.view,
        seed,
        0,
      ),
    );
  };

  const reset = () => {
    setPlaying(false);
    setSim(buildState(initMode, initHidden, initLr, initZero, initView, seed, initEpochs));
  };

  const togglePlay = () => {
    if (!playing && !motionAllowed()) {
      advance(25);
      return;
    }
    lastStepTimeRef.current = 0;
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
      aspect={1.18}
      onReset={reset}
      tasks={taskDefs}
      live={`${sim.mode}: epoch ${sim.epoch}, loss ${sim.loss.toFixed(3)}, accuracy ${(sim.acc * 100).toFixed(0)}%`}
      readout={
        <div class="sim-stats">
          <div class="stat">
            <span>{t.readout.loss}</span>
            <strong class="q" data-testid="mlp-loss">
              {sim.loss.toFixed(3)}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.acc}</span>
            <strong class="q" data-testid="mlp-acc">
              {(sim.acc * 100).toFixed(0)}%
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.epoch}</span>
            <strong class="q" data-testid="mlp-epoch">
              {sim.epoch}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.init}</span>
            <strong class="q">{sim.zeroInit ? t.initKind.zero : t.initKind.random}</strong>
          </div>
        </div>
      }
      controls={
        <>
          <div class="sim-row">
            <Toggle label={t.modes.xor} on={sim.mode === 'xor'} onChange={() => rebuild({ mode: 'xor' })} />
            <Toggle label={t.modes.moons} on={sim.mode === 'moons'} onChange={() => rebuild({ mode: 'moons' })} />
            <Toggle
              label={t.hiddenView}
              on={sim.view === 'hidden'}
              onChange={(on) => setSim((cur) => ({ ...cur, view: on ? 'hidden' : 'input' }))}
            />
            <Toggle
              label={t.zeroInit}
              on={sim.zeroInit}
              onChange={(on) => rebuild({ zeroInit: on })}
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
                advance(10);
              }}
            >
              {t.step}
            </button>
            <button
              type="button"
              class="btn"
              onClick={() => {
                setPlaying(false);
                advance(50);
              }}
            >
              {t.plus50}
            </button>
          </div>
          <Slider
            label={t.hiddenSlider}
            value={sim.hidden}
            min={2}
            max={12}
            step={1}
            format={(v) => String(Math.round(v))}
            onChange={(h) => rebuild({ hidden: h })}
          />
          <Slider
            label={t.lrSlider}
            value={sim.lr}
            min={0.1}
            max={3.0}
            step={0.1}
            format={(v) => v.toFixed(1)}
            onChange={(lr) => setSim((cur) => ({ ...cur, lr }))}
          />
        </>
      }
    />
  );
}
