/**
 * Live figure 7.1a: The Latch task & Constant Error Carousel.
 * Visualizes per-step LSTM gate traces (f_t, i_t, o_t) and cell state c_t alongside
 * log-scale gradient-through-time magnitude (||∂c_T / ∂c_t|| for Full BPTT vs 1997
 * Cell-only vs plain Elman RNN) across lag T and forget-gate bias b_f.
 * Driven by lesson <Step> elements via subscribeSteps(p.id, ...).
 */

import { useEffect, useRef, useState } from 'preact/hooks';
import { LatchSim, memoryTimescaleExp, type LatchMode, type LatchSnapshot } from '~/dl/lstm';
import type { Lang } from '~/i18n';
import { motionAllowed } from '~/progress/settings';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { useFigureCanvas } from './core/canvas';
import { polyline, withAlpha } from './core/ink';
import SimShell, { Slider, Toggle, type TaskDef } from './core/SimShell';

export interface LstmLatchProps {
  id: string;
  lang: Lang;
  lag?: number;
  bf?: number;
  mode?: LatchMode;
  seed?: number;
  tasks?: string[];
}

const SIGNALS = ['A', 'B', 'C', 'D'] as const;

const COPY = {
  en: {
    aria: 'Interactive LSTM Latch and Constant Error Carousel simulation comparing gate traces and gradients through time against an Elman RNN',
    modes: {
      full: 'Full BPTT',
      'cell-only': 'Cell-only (1997)',
      'compare-rnn': 'Compare RNN',
    } as Record<LatchMode, string>,
    play: 'Play',
    pause: 'Pause',
    step: '+10 updates',
    lag: 'Lag T (steps)',
    bf: 'Forget bias b_f',
    readout: {
      tau: 'Timescale 1 + e^(b_f)',
      gradRatio: 'Grad at t=0',
      acc: 'Latch acc',
      updates: 'Updates',
    },
    canvas: {
      gatesTitle: 'Gates (f, i, o) & Cell |c_t| across time',
      gradTitle: 'Gradient through time (log₁₀ scale, relative to t = T − 1)',
      signalLabel: 'Signal',
      predLabel: 'Pred',
      fullLbl: 'LSTM full',
      cellLbl: 'Cell-only ≤ 1',
      rnnLbl: 'RNN',
      fLbl: 'f_t (forget)',
      iLbl: 'i_t (input)',
      oLbl: 'o_t (output)',
      cLbl: '|c_t| (cell)',
    },
    tasks: {
      'forget-bias': 'Raise forget bias b_f to at least +3.0 so the carousel timescale exceeds 21 steps.',
      'cell-only': 'Switch to Cell-only (1997) mode and see the gradient stay strictly ≤ 1 along the cell.',
      'long-lag': 'Push lag T to at least 80 steps and compare the LSTM carousel curve against the RNN.',
    } as Record<string, string>,
  },
  he: {
    aria: 'סימולציה אינטראקטיבית של משימת הבריח וקרוסלת השגיאה הקבועה ב-LSTM מול RNN רגיל',
    modes: {
      full: 'BPTT מלא',
      'cell-only': 'תא בלבד (1997)',
      'compare-rnn': 'השוואה ל-RNN',
    } as Record<LatchMode, string>,
    play: 'נגן',
    pause: 'השהה',
    step: '+10 עדכונים',
    lag: 'השהיה ⁦T⁩ (צעדים)',
    bf: 'הטיית שכחה ⁦b_f⁩',
    readout: {
      tau: 'סקאלת זמן ⁦1 + e^(b_f)⁩',
      gradRatio: 'גרדיאנט ב-⁦t=0⁩',
      acc: 'דיוק בריח',
      updates: 'עדכונים',
    },
    canvas: {
      gatesTitle: 'שערים (f, i, o) ומצב תא |c_t| לאורך הזמן',
      gradTitle: 'גרדיאנט אחורה בזמן (סקאלת log₁₀ יחסית ל-t = T − 1)',
      signalLabel: 'אות',
      predLabel: 'חיזוי',
      fullLbl: 'LSTM מלא',
      cellLbl: 'תא בלבד ≤ 1',
      rnnLbl: 'RNN',
      fLbl: 'f_t (שכחה)',
      iLbl: 'i_t (קלט)',
      oLbl: 'o_t (פלט)',
      cLbl: '|c_t| (תא)',
    },
    tasks: {
      'forget-bias': 'העלו את הטיית השכחה ⁦b_f⁩ ל-⁦+3.0⁩ לפחות כך שסקאלת הזמן תחצה 21 צעדים.',
      'cell-only': 'עברו למצב תא בלבד (1997) וראו שהגרדיאנט לאורך התא נשאר חסום ב-⁦≤ 1⁩.',
      'long-lag': 'הגדילו את ההשהיה ⁦T⁩ ל-80 צעדים לפחות והשוו את עקומת הקרוסלה לעקומת ה-⁦RNN⁩.',
    } as Record<string, string>,
  },
};

function fmtGrad(v: number): string {
  if (!Number.isFinite(v) || v <= 0) return '0';
  if (v >= 0.01) return v.toFixed(3);
  return v.toExponential(1);
}

function fmtTau(v: number): string {
  return v >= 100 ? v.toFixed(0) : v.toFixed(1);
}

export default function LstmLatch(p: LstmLatchProps) {
  const t = COPY[p.lang];
  const seed = p.seed ?? 7;
  const initLag = p.lag ?? 50;
  const initBf = p.bf ?? 3.0;
  const initMode: LatchMode = p.mode ?? 'full';

  const [lag, setLag] = useState(initLag);
  const [bf, setBf] = useState(initBf);
  const [mode, setMode] = useState<LatchMode>(initMode);
  const [playing, setPlaying] = useState(false);

  const simRef = useRef<LatchSim>(new LatchSim({ lag: initLag, bf: initBf, mode: initMode, seed }));
  const [snap, setSnap] = useState<LatchSnapshot>(() => simRef.current.snapshot());

  const playingRef = useRef(playing);
  playingRef.current = playing;
  const snapRef = useRef(snap);
  snapRef.current = snap;
  const modeRef = useRef(mode);
  modeRef.current = mode;
  const lastTickRef = useRef(0);

  const rebuild = (nextLag: number, nextBf: number, nextMode: LatchMode) => {
    setPlaying(false);
    setLag(nextLag);
    setBf(nextBf);
    setMode(nextMode);
    simRef.current = new LatchSim({ lag: nextLag, bf: nextBf, mode: nextMode, seed });
    setSnap(simRef.current.snapshot());
  };

  const advance = (updates: number) => {
    simRef.current.trainSteps(updates);
    setSnap(simRef.current.snapshot());
  };

  // Track interactive tasks
  useEffect(() => {
    if (bf >= 3.0) markTask(`${p.id}:forget-bias`);
    if (mode === 'cell-only') markTask(`${p.id}:cell-only`);
    if (lag >= 80) markTask(`${p.id}:long-lag`);
  }, [bf, mode, lag, p.id]);

  // Subscribe to <Step> messages
  useEffect(
    () =>
      subscribeSteps(p.id, (st) => {
        const nextLag = typeof st.lag === 'number' ? Math.max(10, Math.min(120, Math.round(st.lag))) : lag;
        const nextBf = typeof st.bf === 'number' ? Math.max(-2, Math.min(4, st.bf)) : bf;
        const nextMode: LatchMode =
          st.mode === 'full' || st.mode === 'cell-only' || st.mode === 'compare-rnn' ? st.mode : modeRef.current;
        rebuild(nextLag, nextBf, nextMode);
      }),
    [p.id, seed],
  );

  const { canvasRef, invalidate } = useFigureCanvas(
    ({ ctx, view, palette, t: now }) => {
      if (playingRef.current && now - lastTickRef.current >= 0.14) {
        lastTickRef.current = now;
        advance(4);
      }
      const s = snapRef.current;
      const curMode = modeRef.current;
      const W = view.w;
      const H = view.h;

      ctx.fillStyle = palette.paper;
      ctx.fillRect(0, 0, W, H);

      const padL = 44;
      const padR = 16;
      const plotW = Math.max(40, W - padL - padR);
      const T = s.trace.meanF.length;
      const xOf = (step: number) => padL + (T <= 1 ? 0 : (step / (T - 1)) * plotW);

      // ---- Header strip: Latch tape summary (signal at t=0 -> distractors -> prediction at t=T-1)
      const sigIdx = s.seq[0] ?? 0;
      const predIdx = s.predSignal;
      const ok = sigIdx === predIdx;
      const stripY = 18;
      ctx.font = `600 11px ${palette.fontUi}`;
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'left';
      ctx.fillStyle = palette.ink;
      ctx.fillText(
        `${t.canvas.signalLabel} t=0: ${SIGNALS[sigIdx]}   →   ${T - 1} distractors   →   ${t.canvas.predLabel}: ${SIGNALS[predIdx]} ${ok ? '✓' : '✗'}`,
        padL,
        stripY,
      );

      // ---- Top Panel: Gate traces (f_t, i_t, o_t) and scaled |c_t|
      const topY0 = 36;
      const topH = Math.max(68, Math.floor(H * 0.38));
      const topY1 = topY0 + topH;

      ctx.fillStyle = withAlpha(palette.paper2, 0.7);
      ctx.fillRect(padL, topY0, plotW, topH);
      ctx.strokeStyle = palette.rule;
      ctx.lineWidth = 1;
      ctx.strokeRect(padL, topY0, plotW, topH);

      // Horizontal reference grid 0, 0.5, 1.0
      ctx.font = `10px ${palette.fontUi}`;
      ctx.fillStyle = palette.ink3;
      ctx.textAlign = 'right';
      for (const val of [0, 0.5, 1]) {
        const y = topY1 - val * topH;
        ctx.beginPath();
        ctx.strokeStyle = withAlpha(palette.rule, 0.75);
        ctx.moveTo(padL, y);
        ctx.lineTo(padL + plotW, y);
        ctx.stroke();
        ctx.fillText(val.toFixed(1), padL - 6, y);
      }

      // Panel 1 title
      ctx.textAlign = 'left';
      ctx.fillStyle = palette.ink2;
      ctx.font = `600 10.5px ${palette.fontUi}`;
      ctx.fillText(t.canvas.gatesTitle, padL + 6, topY0 + 11);

      // Compute max |c_t| for visual scaling into [0, 1]
      let maxC = 1;
      for (let k = 0; k < T; k++) if (s.trace.meanAbsC[k] > maxC) maxC = s.trace.meanAbsC[k];

      const makePts = (arr: Float64Array, scale = 1) => {
        const pts: [number, number][] = [];
        for (let k = 0; k < T; k++) {
          const v = Math.max(0, Math.min(1, arr[k] / scale));
          pts.push([xOf(k), topY1 - v * topH]);
        }
        return pts;
      };

      // Draw traces: f_t (solid hot/accent), i_t (dashed cold), o_t (dotted entropy), |c_t| (filled subtle area + solid work)
      const cPts = makePts(s.trace.meanAbsC, maxC);
      if (cPts.length > 1) {
        ctx.save();
        ctx.fillStyle = withAlpha(palette.work, 0.14);
        ctx.beginPath();
        ctx.moveTo(cPts[0][0], topY1);
        for (const [px, py] of cPts) ctx.lineTo(px, py);
        ctx.lineTo(cPts[cPts.length - 1][0], topY1);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }
      polyline(ctx, cPts, palette.work, 1.8);
      polyline(ctx, makePts(s.trace.meanO), palette.entropy, 1.5, { dash: [2, 3] });
      polyline(ctx, makePts(s.trace.meanI), palette.cold, 2.0, { dash: [5, 3] });
      polyline(ctx, makePts(s.trace.meanF), palette.accent, 2.5);

      // Panel 1 compact legend (top right)
      const leg1: [string, string, number[]?][] = [
        [t.canvas.fLbl, palette.accent],
        [t.canvas.iLbl, palette.cold, [4, 2]],
        [t.canvas.oLbl, palette.entropy, [2, 2]],
        [t.canvas.cLbl, palette.work],
      ];
      let lx = padL + plotW - 4;
      const ly = topY0 + 11;
      ctx.font = `10px ${palette.fontUi}`;
      ctx.textAlign = 'right';
      for (let idx = leg1.length - 1; idx >= 0; idx--) {
        const [lbl, col, dash] = leg1[idx];
        const tw = ctx.measureText(lbl).width;
        ctx.fillStyle = palette.ink2;
        ctx.fillText(lbl, lx, ly);
        ctx.save();
        ctx.strokeStyle = col;
        ctx.lineWidth = 2;
        if (dash) ctx.setLineDash(dash);
        ctx.beginPath();
        ctx.moveTo(lx - tw - 16, ly);
        ctx.lineTo(lx - tw - 4, ly);
        ctx.stroke();
        ctx.restore();
        lx -= tw + 24;
      }

      // ---- Bottom Panel: Log-scale Gradient through time (t = 0 .. T-1)
      const botY0 = topY1 + 26;
      const botH = Math.max(78, H - botY0 - 24);
      const botY1 = botY0 + botH;
      const logMin = -6;
      const logMax = 0.6;
      const yOfGrad = (v: number) => {
        const lv = Math.log10(Math.max(1e-8, v));
        const norm = (Math.max(logMin, Math.min(logMax, lv)) - logMin) / (logMax - logMin);
        return botY1 - norm * botH;
      };

      ctx.fillStyle = withAlpha(palette.paper2, 0.7);
      ctx.fillRect(padL, botY0, plotW, botH);
      ctx.strokeStyle = palette.rule;
      ctx.lineWidth = 1;
      ctx.strokeRect(padL, botY0, plotW, botH);

      // Horizontal log-gridlines: 1, 10^-2, 10^-4, 10^-6
      ctx.font = `10px ${palette.fontUi}`;
      ctx.textAlign = 'right';
      for (const exp of [0, -2, -4, -6]) {
        const y = yOfGrad(10 ** exp);
        ctx.beginPath();
        ctx.strokeStyle = exp === 0 ? withAlpha(palette.ink2, 0.45) : withAlpha(palette.rule, 0.75);
        if (exp === 0) ctx.setLineDash([4, 4]);
        ctx.moveTo(padL, y);
        ctx.lineTo(padL + plotW, y);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = palette.ink3;
        ctx.fillText(exp === 0 ? '1' : `10^${exp}`, padL - 6, y);
      }

      // Panel 2 title
      ctx.textAlign = 'left';
      ctx.fillStyle = palette.ink2;
      ctx.font = `600 10.5px ${palette.fontUi}`;
      ctx.fillText(t.canvas.gradTitle, padL + 6, botY0 + 11);

      const gradPts = (arr: Float64Array) => {
        const pts: [number, number][] = [];
        for (let k = 0; k < T; k++) pts.push([xOf(k), yOfGrad(arr[k])]);
        return pts;
      };

      // Always draw all three curves with clear visual hierarchy (active mode boldest, distinct dash styles)
      polyline(ctx, gradPts(s.rnnGrad), palette.hot, curMode === 'compare-rnn' ? 3.0 : 1.7, {
        dash: [2, 3],
        alpha: curMode === 'compare-rnn' ? 1 : 0.75,
      });
      polyline(ctx, gradPts(s.lstmCellOnlyGrad), palette.cold, curMode === 'cell-only' ? 3.0 : 1.9, {
        dash: [6, 3],
        alpha: curMode === 'cell-only' ? 1 : 0.85,
      });
      polyline(ctx, gradPts(s.lstmFullGrad), palette.accent, curMode === 'full' ? 3.0 : 1.9, {
        alpha: curMode === 'full' ? 1 : 0.8,
      });

      // Marker dots at t = 0 (signal step) so values are readable at a glance
      const mark0 = (val: number, color: string, shape: 'circle' | 'square' | 'diamond') => {
        const x = xOf(0);
        const y = yOfGrad(val);
        ctx.save();
        ctx.fillStyle = color;
        ctx.strokeStyle = palette.paper;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        if (shape === 'circle') ctx.arc(x, y, 4.5, 0, Math.PI * 2);
        else if (shape === 'square') ctx.rect(x - 4, y - 4, 8, 8);
        else {
          ctx.moveTo(x, y - 5);
          ctx.lineTo(x + 5, y);
          ctx.lineTo(x, y + 5);
          ctx.lineTo(x - 5, y);
          ctx.closePath();
        }
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      };
      mark0(s.rnnGrad[0], palette.hot, 'diamond');
      mark0(s.lstmCellOnlyGrad[0], palette.cold, 'square');
      mark0(s.lstmFullGrad[0], palette.accent, 'circle');

      // Panel 2 legend
      const leg2: [string, string, number[]?][] = [
        [t.canvas.fullLbl, palette.accent],
        [t.canvas.cellLbl, palette.cold, [5, 2]],
        [t.canvas.rnnLbl, palette.hot, [2, 2]],
      ];
      let lx2 = padL + plotW - 4;
      const ly2 = botY0 + 11;
      ctx.font = `10px ${palette.fontUi}`;
      ctx.textAlign = 'right';
      for (let idx = leg2.length - 1; idx >= 0; idx--) {
        const [lbl, col, dash] = leg2[idx];
        const tw = ctx.measureText(lbl).width;
        ctx.fillStyle = palette.ink2;
        ctx.fillText(lbl, lx2, ly2);
        ctx.save();
        ctx.strokeStyle = col;
        ctx.lineWidth = 2.2;
        if (dash) ctx.setLineDash(dash);
        ctx.beginPath();
        ctx.moveTo(lx2 - tw - 16, ly2);
        ctx.lineTo(lx2 - tw - 4, ly2);
        ctx.stroke();
        ctx.restore();
        lx2 -= tw + 24;
      }

      // X-axis labels
      ctx.font = `10px ${palette.fontUi}`;
      ctx.fillStyle = palette.ink3;
      ctx.textAlign = 'left';
      ctx.fillText('t = 0 (signal)', padL, botY1 + 13);
      ctx.textAlign = 'center';
      ctx.fillText(`t = ${Math.floor(T / 2)}`, padL + plotW / 2, botY1 + 13);
      ctx.textAlign = 'right';
      ctx.fillText(`t = ${T - 1} (readout)`, padL + plotW, botY1 + 13);
    },
    { worldWidth: 10, worldHeight: 8, animate: playing },
  );

  useEffect(() => {
    invalidate();
  }, [snap, mode, invalidate]);

  const togglePlay = () => {
    if (!playing && !motionAllowed()) {
      advance(10);
      return;
    }
    lastTickRef.current = 0;
    setPlaying((v) => !v);
  };

  const reset = () => {
    rebuild(initLag, initBf, initMode);
  };

  const taskDefs: TaskDef[] = (p.tasks ?? [])
    .filter((id) => id in t.tasks)
    .map((id) => ({ id, label: t.tasks[id] }));

  const tau = memoryTimescaleExp(bf);

  return (
    <SimShell
      fig={p.id}
      lang={p.lang}
      label={t.aria}
      canvasRef={canvasRef}
      aspect={1.25}
      onReset={reset}
      tasks={taskDefs}
      live={`LSTM Latch: T=${lag}, b_f=${bf.toFixed(1)}, tau=${fmtTau(tau)}, gradRatio=${fmtGrad(snap.gradRatio)}, acc=${(snap.acc * 100).toFixed(0)}%`}
      readout={
        <div class="sim-stats">
          <div class="stat">
            <span>{t.readout.tau}</span>
            <strong class="q" data-testid="lstm-tau">
              {fmtTau(tau)}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.gradRatio}</span>
            <strong class="q" data-testid="lstm-grad-ratio">
              {fmtGrad(snap.gradRatio)}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.acc}</span>
            <strong class="q" data-testid="lstm-acc">
              {(snap.acc * 100).toFixed(0)}%
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.updates}</span>
            <strong class="q" data-testid="lstm-updates">
              {snap.step}
            </strong>
          </div>
        </div>
      }
      controls={
        <>
          <div class="sim-row">
            <Toggle label={t.modes.full} on={mode === 'full'} onChange={() => rebuild(lag, bf, 'full')} />
            <Toggle label={t.modes['cell-only']} on={mode === 'cell-only'} onChange={() => rebuild(lag, bf, 'cell-only')} />
            <Toggle label={t.modes['compare-rnn']} on={mode === 'compare-rnn'} onChange={() => rebuild(lag, bf, 'compare-rnn')} />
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
          </div>
          <Slider
            label={t.lag}
            value={lag}
            min={10}
            max={120}
            step={2}
            format={(v) => String(v)}
            onChange={(nextLag) => rebuild(nextLag, bf, mode)}
          />
          <Slider
            label={t.bf}
            value={bf}
            min={-2}
            max={4}
            step={0.2}
            format={(v) => (v >= 0 ? `+${v.toFixed(1)}` : v.toFixed(1))}
            onChange={(nextBf) => rebuild(lag, nextBf, mode)}
          />
        </>
      }
    />
  );
}
