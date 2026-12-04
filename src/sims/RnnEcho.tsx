/**
 * Live figure 6.1a: Elman RNN on the Echo task & BPTT gradient decay through time.
 * Top half: input, target (shifted by delay d), and predicted symbol ribbon (shape + letter + colour).
 * Bottom half: per-lag gradient norm ||∂L_T / ∂h_{T-k}|| across lags k = 0..12 on a log scale,
 * showing the delay marker d and truncation wall K.
 */

import { useEffect, useRef, useState } from 'preact/hooks';
import { EchoTrainer, type EchoEvalSummary } from '~/dl/rnn';
import type { Lang } from '~/i18n';
import { motionAllowed } from '~/progress/settings';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { useFigureCanvas } from './core/canvas';
import { withAlpha } from './core/ink';
import SimShell, { Slider, Toggle, type TaskDef } from './core/SimShell';

export interface RnnEchoProps {
  id: string;
  lang: Lang;
  delay?: number;
  /** 0 = full BPTT; 1..12 = truncated horizon K */
  truncate?: number;
  spectral?: number;
  clip?: boolean;
  steps?: number;
  seed?: number;
  tasks?: string[];
}

const MAX_LAG = 12;
const SYMBOLS = ['A', 'B', 'C', 'D'] as const;

const COPY = {
  en: {
    aria: 'Interactive Elman RNN learning the Echo task with live symbol ribbon and BPTT gradient-norm bar chart',
    play: 'Play',
    pause: 'Pause',
    step: 'Step',
    plus20: '+20 updates',
    fullBptt: 'Full BPTT',
    clipOn: 'Clip ‖g‖ ≤ 1',
    delay: 'Delay d',
    horizon: 'Truncation K',
    spectral: 'Spectral ρ',
    fullTag: 'Full',
    readout: {
      acc: 'Echo accuracy',
      grad: '‖∂L/∂h‖ at lag d',
      steps: 'Updates',
      rho: 'ρ(W_hh)',
    },
    canvas: {
      ribbonTitle: 'Echo tape (test sequence)',
      inp: 'Input',
      tgt: 'Target',
      prd: 'Pred',
      gradTitle: 'Gradient norm ‖∂L_T / ∂h_{T−k}‖ by lag k (log scale)',
      lagAxis: 'lag k (steps back)',
      cut: 'cut K',
    },
    tasks: {
      'echo-full': 'With Full BPTT (d ≥ 3), train until Echo accuracy reaches at least 90%.',
      truncate: 'Enable truncation with K ≤ d (for example K = 1, Elman) and watch ‖∂L/∂h‖ at lag d drop to 0.',
      spectral: 'Drag spectral scale ρ below 0.65 (vanishing) or above 1.25 (exploding) to see the lag bars bend.',
    } as Record<string, string>,
  },
  he: {
    aria: 'סימולציה אינטראקטיבית של רשת RNN במשימת ההד עם סרט סמלים וגרף דעיכת הגרדיאנט בזמן',
    play: 'נגן',
    pause: 'השהה',
    step: 'צעד',
    plus20: '+20 עדכונים',
    fullBptt: 'BPTT מלא',
    clipOn: 'קטימה ⁦‖g‖ ≤ 1⁩',
    delay: 'השהיה ⁦d⁩',
    horizon: 'אופק קטימה ⁦K⁩',
    spectral: 'רדיוס ספקטרלי ⁦ρ⁩',
    fullTag: 'מלא',
    readout: {
      acc: 'דיוק הד',
      grad: '⁦‖∂L/∂h‖⁩ בפיגור ⁦d⁩',
      steps: 'עדכונים',
      rho: '⁦ρ(W_hh)⁩',
    },
    canvas: {
      ribbonTitle: 'Echo tape (test sequence)',
      inp: 'In',
      tgt: 'Tgt',
      prd: 'Pred',
      gradTitle: '‖∂L_T / ∂h_{T−k}‖ vs lag k (log)',
      lagAxis: 'lag k',
      cut: 'cut K',
    },
    tasks: {
      'echo-full': 'במצב ⁦Full BPTT⁩ (עם ⁦d ≥ 3⁩), אמנו עד שדיוק ההד מגיע לפחות ל-⁦90%⁩.',
      truncate: 'הפעילו קטימה עם ⁦K ≤ d⁩ (למשל ⁦K = 1⁩, אלמן) וראו ש-⁦‖∂L/∂h‖⁩ בפיגור ⁦d⁩ מתאפס.',
      spectral: 'גררו את הסקאלה הספקטרלית ⁦ρ⁩ מתחת ל-⁦0.65⁩ (דעיכה) או מעל ⁦1.25⁩ (התפוצצות) וראו את עמודות הפיגור משתנות.',
    } as Record<string, string>,
  },
};

interface SimState {
  delay: number;
  truncate: number;
  lastK: number;
  spectral: number;
  clip: boolean;
  steps: number;
  evalData: EchoEvalSummary;
}

function createRun(
  delay: number,
  truncate: number,
  spectral: number,
  clip: boolean,
  steps: number,
  seed: number,
): { trainer: EchoTrainer; evalData: EchoEvalSummary } {
  const trainer = new EchoTrainer({
    delay,
    truncate,
    spectral,
    clipNorm: clip ? 1.0 : null,
    lr: 0.015,
    batchSize: 12,
    seed,
  });
  if (steps > 0) trainer.step(steps);
  return { trainer, evalData: trainer.evaluate(MAX_LAG) };
}

export default function RnnEcho(p: RnnEchoProps) {
  const t = COPY[p.lang];
  const seed = p.seed ?? 3;
  const initDelay = p.delay ?? 3;
  const initTruncate = p.truncate ?? 0;
  const initSpectral = p.spectral ?? 1.0;
  const initClip = p.clip ?? true;
  const initSteps = p.steps ?? 0;

  const trainerRef = useRef<EchoTrainer | null>(null);
  const [sim, setSim] = useState<SimState>(() => {
    const { trainer, evalData } = createRun(initDelay, initTruncate, initSpectral, initClip, initSteps, seed);
    trainerRef.current = trainer;
    return {
      delay: initDelay,
      truncate: initTruncate,
      lastK: initTruncate > 0 ? initTruncate : 4,
      spectral: initSpectral,
      clip: initClip,
      steps: trainer.steps,
      evalData,
    };
  });
  const [playing, setPlaying] = useState(false);

  const simRef = useRef(sim);
  simRef.current = sim;
  const playingRef = useRef(playing);
  playingRef.current = playing;
  const lastTickRef = useRef(0);

  const rebuild = (delay: number, truncate: number, spectral: number, clip: boolean, steps = 0) => {
    const { trainer, evalData } = createRun(delay, truncate, spectral, clip, steps, seed);
    trainerRef.current = trainer;
    setSim((cur) => ({
      delay,
      truncate,
      lastK: truncate > 0 ? truncate : cur.lastK,
      spectral,
      clip,
      steps: trainer.steps,
      evalData,
    }));
  };

  const advance = (count: number) => {
    const tr = trainerRef.current;
    if (!tr) return;
    tr.step(count);
    const evalData = tr.evaluate(MAX_LAG);
    setSim((cur) => ({ ...cur, steps: tr.steps, evalData }));
  };

  // Track task completions & auto-stop once echo reaches 99% under full BPTT
  useEffect(() => {
    if (sim.truncate === 0 && sim.delay >= 3 && sim.evalData.accuracy >= 0.9 && sim.steps > 0) {
      markTask(`${p.id}:echo-full`);
    }
    if (sim.truncate > 0 && sim.truncate <= sim.delay) {
      markTask(`${p.id}:truncate`);
    }
    if (sim.spectral <= 0.65 || sim.spectral >= 1.25) {
      markTask(`${p.id}:spectral`);
    }
    if (playing && sim.steps >= 500) {
      setPlaying(false);
    }
  }, [sim, playing, p.id]);

  const { canvasRef, invalidate } = useFigureCanvas(
    ({ ctx, view, palette, t: now }) => {
      if (playingRef.current && now - lastTickRef.current >= 0.08) {
        lastTickRef.current = now;
        advance(4);
      }

      const s = simRef.current;
      const ev = s.evalData;
      const w = view.w;
      const h = view.h;

      ctx.fillStyle = palette.paper;
      ctx.fillRect(0, 0, w, h);

      const symColors = [palette.cold, palette.hot, palette.velocity, palette.entropy];
      const drawGlyph = (sym: number, cx: number, cy: number, r: number) => {
        ctx.save();
        ctx.fillStyle = symColors[sym % 4];
        ctx.strokeStyle = palette.ink;
        ctx.lineWidth = 1;
        ctx.beginPath();
        if (sym === 0) {
          ctx.arc(cx, cy, r, 0, Math.PI * 2);
        } else if (sym === 1) {
          ctx.rect(cx - r * 0.88, cy - r * 0.88, r * 1.76, r * 1.76);
        } else if (sym === 2) {
          ctx.moveTo(cx, cy - r * 1.05);
          ctx.lineTo(cx + r, cy + r * 0.85);
          ctx.lineTo(cx - r, cy + r * 0.85);
          ctx.closePath();
        } else {
          ctx.moveTo(cx, cy - r * 1.1);
          ctx.lineTo(cx + r * 1.1, cy);
          ctx.lineTo(cx, cy + r * 1.1);
          ctx.lineTo(cx - r * 1.1, cy);
          ctx.closePath();
        }
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = '#ffffff';
        ctx.font = `700 ${Math.max(8, Math.round(r * 1.15))}px ${palette.fontUi}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(SYMBOLS[sym % 4], cx, cy + 0.5);
        ctx.restore();
      };

      // ---- Top Panel: Echo Ribbon (input / target / prediction) ----
      const left = 48;
      const right = w - 14;
      const ribbonTop = 22;
      const splitY = Math.round(h * 0.45);
      const ribbonW = Math.max(60, right - left);
      const nCols = Math.min(ev.tapeSymbols.length, w < 380 ? 14 : 18);
      const colW = ribbonW / nCols;
      const cxOf = (col: number) => left + (col + 0.5) * colW;
      const rowStep = (splitY - ribbonTop - 16) / 3;
      const yInp = ribbonTop + rowStep * 0.6;
      const yTgt = ribbonTop + rowStep * 1.6;
      const yPrd = ribbonTop + rowStep * 2.6;
      const r = Math.min(8.5, colW * 0.38, rowStep * 0.34);

      ctx.fillStyle = palette.ink;
      ctx.font = `600 11px ${palette.fontUi}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(t.canvas.ribbonTitle, left, 6);

      ctx.fillStyle = palette.ink2;
      ctx.font = `500 10px ${palette.fontUi}`;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(t.canvas.inp, left - 6, yInp);
      ctx.fillText(t.canvas.tgt, left - 6, yTgt);
      ctx.fillText(t.canvas.prd, left - 6, yPrd);

      // Subtle guide rules
      ctx.strokeStyle = withAlpha(palette.rule, 0.8);
      ctx.lineWidth = 1;
      for (const y of [yInp, yTgt, yPrd]) {
        ctx.beginPath();
        ctx.moveTo(left, y);
        ctx.lineTo(right, y);
        ctx.stroke();
      }

      for (let col = 0; col < nCols; col++) {
        const cx = cxOf(col);
        drawGlyph(ev.tapeSymbols[col], cx, yInp, r);
        if (col < s.delay) {
          ctx.fillStyle = palette.ink3;
          ctx.font = `600 12px ${palette.fontUi}`;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText('·', cx, yTgt);
          ctx.fillText('·', cx, yPrd);
        } else {
          drawGlyph(ev.tapeTargets[col], cx, yTgt, r);
          drawGlyph(ev.tapePreds[col], cx, yPrd, r);
          if (ev.tapePreds[col] !== ev.tapeTargets[col]) {
            ctx.strokeStyle = palette.accent;
            ctx.lineWidth = 1.6;
            ctx.strokeRect(cx - r - 2.5, yPrd - r - 2.5, 2 * r + 5, 2 * r + 5);
          }
        }
      }

      // Diagonal arrow illustrating lag d from input[c0] to target[c0 + d]
      if (s.delay < nCols) {
        const c0 = Math.max(0, nCols - 2 - s.delay);
        const x0 = cxOf(c0);
        const x1 = cxOf(c0 + s.delay);
        ctx.save();
        ctx.strokeStyle = palette.ink;
        ctx.fillStyle = palette.ink;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(x0, yInp + r + 2);
        ctx.lineTo(x1, yTgt - r - 2);
        ctx.stroke();
        const ang = Math.atan2(yTgt - r - 2 - (yInp + r + 2), x1 - x0);
        ctx.beginPath();
        ctx.moveTo(x1, yTgt - r - 2);
        ctx.lineTo(x1 - 6 * Math.cos(ang - 0.45), yTgt - r - 2 - 6 * Math.sin(ang - 0.45));
        ctx.lineTo(x1 - 6 * Math.cos(ang + 0.45), yTgt - r - 2 - 6 * Math.sin(ang + 0.45));
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }

      // Divider
      ctx.strokeStyle = palette.rule;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(10, splitY);
      ctx.lineTo(w - 10, splitY);
      ctx.stroke();

      // ---- Bottom Panel: Per-lag Gradient Norm Bar Chart (log scale) ----
      const chartTop = splitY + 24;
      const chartBottom = h - 26;
      const chartH = Math.max(40, chartBottom - chartTop);
      const logMin = -4;
      const logMax = 2;
      const yOfVal = (v: number) => {
        const clamped = Math.max(10 ** logMin, Math.min(10 ** logMax, v));
        const frac = (Math.log10(clamped) - logMin) / (logMax - logMin);
        return chartBottom - frac * chartH;
      };

      ctx.fillStyle = palette.ink;
      ctx.font = `600 11px ${palette.fontUi}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(t.canvas.gradTitle, left, splitY + 7);

      // Horizontal log grid lines
      for (const exp of [-4, -2, 0, 2]) {
        const y = yOfVal(10 ** exp);
        ctx.strokeStyle = exp === 0 ? withAlpha(palette.ink2, 0.5) : withAlpha(palette.rule, 0.7);
        ctx.lineWidth = exp === 0 ? 1.2 : 1;
        ctx.beginPath();
        ctx.moveTo(left, y);
        ctx.lineTo(right, y);
        ctx.stroke();

        ctx.fillStyle = palette.ink2;
        ctx.font = `500 9.5px ${palette.fontUi}`;
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(exp === 0 ? '1' : `1e${exp}`, left - 5, y);
      }

      // Axes
      ctx.strokeStyle = palette.ink2;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(left, chartTop);
      ctx.lineTo(left, chartBottom);
      ctx.lineTo(right, chartBottom);
      ctx.stroke();

      // Bars for k = 0 .. MAX_LAG
      const slot = ribbonW / (MAX_LAG + 1);
      const bw = Math.max(5, slot * 0.66);
      for (let k = 0; k <= MAX_LAG; k++) {
        const val = ev.gradProfile[k];
        const bx = left + k * slot + (slot - bw) / 2;
        const cut = s.truncate > 0 && k >= s.truncate;
        if (!cut && val > 0) {
          const y = yOfVal(val);
          ctx.fillStyle = k === s.delay ? palette.accent : val > 1.05 ? palette.hot : palette.cold;
          ctx.fillRect(bx, y, bw, Math.max(2, chartBottom - y));
        } else {
          // Cross-hatch stub indicating truncated (zero) gradient
          ctx.strokeStyle = palette.ink3;
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(bx + 1, chartBottom - 4);
          ctx.lineTo(bx + bw - 1, chartBottom - 1);
          ctx.moveTo(bx + bw - 1, chartBottom - 4);
          ctx.lineTo(bx + 1, chartBottom - 1);
          ctx.stroke();
        }

        if (k % 2 === 0 || k === s.delay) {
          ctx.fillStyle = k === s.delay ? palette.accent : palette.ink2;
          ctx.font = `${k === s.delay ? '700' : '500'} 10px ${palette.fontUi}`;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'top';
          ctx.fillText(String(k), left + (k + 0.5) * slot, chartBottom + 4);
        }
      }

      // Delay marker line (solid accent)
      if (s.delay <= MAX_LAG) {
        const dx = left + (s.delay + 0.5) * slot;
        ctx.save();
        ctx.strokeStyle = palette.accent;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(dx, chartTop);
        ctx.lineTo(dx, chartBottom);
        ctx.stroke();
        ctx.fillStyle = palette.accent;
        ctx.font = `700 10px ${palette.fontUi}`;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'top';
        ctx.fillText(`d=${s.delay}`, Math.min(dx + 3, right - 26), chartTop + 2);
        ctx.restore();
      }

      // Truncation wall (dashed)
      if (s.truncate > 0 && s.truncate <= MAX_LAG) {
        const kx = left + s.truncate * slot;
        ctx.save();
        ctx.strokeStyle = palette.ink;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(kx, chartTop);
        ctx.lineTo(kx, chartBottom);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = palette.ink;
        ctx.font = `600 10px ${palette.fontUi}`;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'top';
        ctx.fillText(`K=${s.truncate}`, Math.min(kx + 3, right - 28), chartTop + 14);
        ctx.restore();
      }

      ctx.fillStyle = palette.ink3;
      ctx.font = `500 9.5px ${palette.fontUi}`;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'bottom';
      ctx.fillText(t.canvas.lagAxis, right, h - 2);
    },
    { worldWidth: 10, worldHeight: 8.5, animate: playing },
  );

  useEffect(() => {
    invalidate();
  }, [sim, invalidate]);

  useEffect(
    () =>
      subscribeSteps(p.id, (st) => {
        setPlaying(false);
        const cur = simRef.current;
        const delay = typeof st.delay === 'number' ? st.delay : cur.delay;
        const truncate = typeof st.truncate === 'number' ? st.truncate : cur.truncate;
        const spectral = typeof st.spectral === 'number' ? st.spectral : cur.spectral;
        const clip = typeof st.clip === 'boolean' ? st.clip : cur.clip;
        const steps = typeof st.steps === 'number' ? st.steps : 0;
        rebuild(delay, truncate, spectral, clip, steps);
        if (st.play === true && motionAllowed()) {
          lastTickRef.current = 0;
          setPlaying(true);
        }
      }),
    [p.id, seed],
  );

  const reset = () => {
    setPlaying(false);
    rebuild(initDelay, initTruncate, initSpectral, initClip, initSteps);
  };

  const togglePlay = () => {
    if (!playing && !motionAllowed()) {
      advance(20);
      return;
    }
    lastTickRef.current = 0;
    setPlaying((v) => !v);
  };

  const gradAtDelay = sim.evalData.gradProfile[Math.min(sim.delay, MAX_LAG)] ?? 0;
  const gradFmt = gradAtDelay === 0 ? '0.000' : gradAtDelay < 0.001 || gradAtDelay >= 100 ? gradAtDelay.toExponential(1) : gradAtDelay.toFixed(3);

  const taskDefs: TaskDef[] = (p.tasks ?? [])
    .filter((id) => id in t.tasks)
    .map((id) => ({ id, label: t.tasks[id] }));

  return (
    <SimShell
      fig={p.id}
      lang={p.lang}
      label={t.aria}
      canvasRef={canvasRef}
      aspect={1.15}
      onReset={reset}
      tasks={taskDefs}
      live={`Delay d=${sim.delay}, truncation=${sim.truncate === 0 ? 'full' : sim.truncate}, accuracy ${(sim.evalData.accuracy * 100).toFixed(0)}%, gradient at lag d=${gradFmt}`}
      readout={
        <div class="sim-stats">
          <div class="stat">
            <span>{t.readout.acc}</span>
            <strong class="q" data-testid="rnn-acc">
              {(sim.evalData.accuracy * 100).toFixed(0)}%
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.grad}</span>
            <strong class="q" data-testid="rnn-grad">
              {gradFmt}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.steps}</span>
            <strong class="q">{sim.steps}</strong>
          </div>
          <div class="stat">
            <span>{t.readout.rho}</span>
            <strong class="q">{sim.evalData.rho.toFixed(2)}</strong>
          </div>
        </div>
      }
      controls={
        <>
          <div class="sim-row">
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
              {t.plus20}
            </button>
            <Toggle
              label={t.fullBptt}
              on={sim.truncate === 0}
              onChange={(on) => {
                setPlaying(false);
                rebuild(sim.delay, on ? 0 : sim.lastK, sim.spectral, sim.clip, 0);
              }}
            />
            <Toggle
              label={t.clipOn}
              on={sim.clip}
              onChange={(on) => {
                setPlaying(false);
                rebuild(sim.delay, sim.truncate, sim.spectral, on, 0);
              }}
            />
          </div>
          <Slider
            label={t.delay}
            value={sim.delay}
            min={1}
            max={10}
            step={1}
            format={(v) => `d = ${v}`}
            onChange={(d) => {
              setPlaying(false);
              rebuild(d, sim.truncate, sim.spectral, sim.clip, 0);
            }}
          />
          <Slider
            label={t.horizon}
            value={sim.truncate === 0 ? sim.lastK : sim.truncate}
            min={1}
            max={12}
            step={1}
            format={(v) => (sim.truncate === 0 ? t.fullTag : `K = ${v}`)}
            onChange={(k) => {
              setPlaying(false);
              rebuild(sim.delay, k, sim.spectral, sim.clip, 0);
            }}
          />
          <Slider
            label={t.spectral}
            value={sim.spectral}
            min={0.4}
            max={1.4}
            step={0.05}
            format={(v) => v.toFixed(2)}
            onChange={(rho) => {
              setPlaying(false);
              rebuild(sim.delay, sim.truncate, rho, sim.clip, 0);
            }}
          />
        </>
      }
    />
  );
}
