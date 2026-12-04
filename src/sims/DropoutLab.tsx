/**
 * Live figure 4.1a: Dropout vs. Memorization on a noisy two-moons dataset.
 *
 * A wide 2 -> 48 -> 48 -> 2 ReLU network trains with Adam and inverted dropout on 40 noisy
 * points (including 5 deliberately flipped labels) while evaluated on 240 fresh validation points.
 * Left panel: 2D decision regions (in Eval mode: full network; in Train mode: current thinned
 * sub-network scaled by 1/(1-p)) + training points (circles/squares with +/- glyphs; flipped
 * labels ringed). Top-right: the two 48-unit hidden layers showing active vs dropped neurons and
 * the inverted scale factor. Bottom-right: live Train vs Validation cross-entropy loss curves.
 */

import { useEffect, useRef, useState } from 'preact/hooks';
import {
  DropoutNet,
  MOONS_DOMAIN,
  makeNoisyMoons,
  type DatasetSplit,
  type EpochRecord,
} from '~/dl/dropout';
import { uniform } from '~/dl/perceptron';
import type { Lang } from '~/i18n';
import { motionAllowed } from '~/progress/settings';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { useFigureCanvas } from './core/canvas';
import { withAlpha } from './core/ink';
import SimShell, { Slider, Toggle, type TaskDef } from './core/SimShell';

export interface DropoutLabProps {
  id: string;
  lang: Lang;
  p?: number;
  epochs?: number;
  evalMode?: boolean;
  seed?: number;
  tasks?: string[];
}

const MAX_EPOCHS = 240;
const HIDDEN = 48;

const COPY = {
  en: {
    aria: 'Interactive inverted dropout simulation showing decision boundary, active hidden neurons, and train versus validation loss curves',
    play: 'Play',
    pause: 'Pause',
    step: '+1 epoch',
    jump20: '+20 epochs',
    modeTrain: 'Train mode (masked)',
    modeEval: 'Eval mode (full net)',
    pLabel: 'Dropout rate p',
    readout: {
      train: 'Train loss',
      val: 'Val loss',
      epoch: 'Epoch',
      scale: 'Active scale',
    },
    canvas: {
      planeTrain: 'Thinned net (train)',
      planeEval: 'Full net (eval)',
      maskEval: 'Eval: all 48/48 on (×1.00)',
      maskTrain: (p: number, s: string) => `Train: p=${p.toFixed(2)} (×${s})`,
      h1: 'H1',
      h2: 'H2',
      lossTitle: 'Cross-entropy loss',
      trainLeg: 'Train',
      valLeg: 'Val',
    },
    tasks: {
      memorize: 'At p = 0, train until train loss drops below 0.15 while validation loss climbs above 0.65.',
      regularize: 'Raise dropout to p ≥ 0.35 and train at least 60 epochs — keep the val−train loss gap below 0.45.',
      'eval-mode': 'With p > 0, toggle between Train mode (masked units scaled by 1/(1−p)) and Eval mode (full network).',
    } as Record<string, string>,
  },
  he: {
    aria: 'סימולציה אינטראקטיבית של inverted dropout המציגה גבול החלטה, נוירונים נסתרים פעילים ועקומות הפסד אימון מול אימות',
    play: 'נגן',
    pause: 'השהה',
    step: 'אפוק +1',
    jump20: 'אפוקים +20',
    modeTrain: 'מצב אימון (מסכה)',
    modeEval: 'מצב הערכה (רשת מלאה)',
    pLabel: 'שיעור השמטה ⁦p⁩',
    readout: {
      train: 'הפסד אימון',
      val: 'הפסד אימות',
      epoch: 'אפוק',
      scale: 'מקדם קנה מידה',
    },
    canvas: {
      planeTrain: 'רשת מדוללת (אימון)',
      planeEval: 'רשת מלאה (הערכה)',
      maskEval: 'הערכה: 48/48 פעילים (×1.00)',
      maskTrain: (p: number, s: string) => `אימון: p=${p.toFixed(2)} (×${s})`,
      h1: 'H1',
      h2: 'H2',
      lossTitle: 'הפסד אנטרופיה צולבת',
      trainLeg: 'אימון',
      valLeg: 'אימות',
    },
    tasks: {
      memorize: 'כאשר ⁦p = 0⁩, אמנו עד שהפסד האימון יורד מתחת ל-0.15 בעוד הפסד האימות עולה מעל 0.65.',
      regularize: 'העלו את ⁦p ≥ 0.35⁩ ואמנו לפחות 60 אפוקים — שמרו על פער אימות−אימון קטן מ-0.45.',
      'eval-mode': 'כאשר ⁦p > 0⁩, החליפו בין מצב אימון (יחידות פעילות מוכפלות ב-⁦1/(1−p)⁩) לבין מצב הערכה (רשת מלאה).',
    } as Record<string, string>,
  },
};

interface SimRuntime {
  p: number;
  evalMode: boolean;
  epoch: number;
  data: DatasetSplit;
  net: DropoutNet;
  dropRand: () => number;
  history: EpochRecord[];
}

function buildRuntime(p: number, epochs: number, evalMode: boolean, seed: number): SimRuntime {
  const clampedP = Math.max(0, Math.min(0.7, Math.round(p * 20) / 20));
  const clampedEpochs = Math.max(0, Math.min(MAX_EPOCHS, Math.round(epochs)));
  const data = makeNoisyMoons(seed);
  const net = new DropoutNet(seed + 1, HIDDEN);
  const dropRand = uniform(seed + 2);
  const initTr = net.evaluate(data.train, true);
  const initVa = net.evaluate(data.val, true);
  const history: EpochRecord[] = [
    { epoch: 0, trainLoss: initTr.loss, valLoss: initVa.loss, trainAcc: initTr.acc, valAcc: initVa.acc },
  ];
  if (clampedEpochs === 0 && clampedP > 0) {
    net.sampleDisplayMask(clampedP, dropRand);
  }
  for (let e = 1; e <= clampedEpochs; e++) {
    net.trainEpoch(data.train, clampedP, dropRand);
    const tr = net.evaluate(data.train, true);
    const va = net.evaluate(data.val, true);
    history.push({ epoch: e, trainLoss: tr.loss, valLoss: va.loss, trainAcc: tr.acc, valAcc: va.acc });
  }
  return { p: clampedP, evalMode, epoch: clampedEpochs, data, net, dropRand, history };
}

export default function DropoutLab(props: DropoutLabProps) {
  const t = COPY[props.lang];
  const seed = props.seed ?? 11;
  const initP = props.p ?? 0.0;
  const initEpochs = props.epochs ?? 0;
  const initEval = props.evalMode ?? true;

  const rtRef = useRef<SimRuntime | null>(null);
  if (!rtRef.current) {
    rtRef.current = buildRuntime(initP, initEpochs, initEval, seed);
  }

  const [tick, setTick] = useState(0);
  const [playing, setPlaying] = useState(false);
  const playingRef = useRef(playing);
  playingRef.current = playing;
  const lastStepTimeRef = useRef(0);

  const bump = () => setTick((v) => v + 1);

  const advance = (count: number) => {
    const rt = rtRef.current;
    if (!rt || rt.epoch >= MAX_EPOCHS) {
      setPlaying(false);
      return;
    }
    const steps = Math.min(count, MAX_EPOCHS - rt.epoch);
    for (let i = 0; i < steps; i++) {
      rt.net.trainEpoch(rt.data.train, rt.p, rt.dropRand);
      rt.epoch += 1;
      const tr = rt.net.evaluate(rt.data.train, true);
      const va = rt.net.evaluate(rt.data.val, true);
      rt.history.push({ epoch: rt.epoch, trainLoss: tr.loss, valLoss: va.loss, trainAcc: tr.acc, valAcc: va.acc });
    }
    if (rt.epoch >= MAX_EPOCHS) setPlaying(false);
    bump();
  };

  const latest = rtRef.current.history.at(-1)!;
  const curP = rtRef.current.p;
  const curEval = rtRef.current.evalMode;
  const curEpoch = rtRef.current.epoch;

  // Record guided task completions
  useEffect(() => {
    if (curP === 0 && curEpoch >= 40 && latest.trainLoss < 0.15 && latest.valLoss > 0.65) {
      markTask(`${props.id}:memorize`);
    }
    if (curP >= 0.35 && curEpoch >= 60 && latest.valLoss - latest.trainLoss < 0.45) {
      markTask(`${props.id}:regularize`);
    }
  }, [curP, curEpoch, latest.trainLoss, latest.valLoss, props.id]);

  const { canvasRef, invalidate } = useFigureCanvas(
    ({ ctx, view, palette, t: now }) => {
      if (playingRef.current && now - lastStepTimeRef.current >= 0.08) {
        lastStepTimeRef.current = now;
        advance(2);
      }

      const rt = rtRef.current!;
      const W = view.w;
      const H = view.h;

      ctx.fillStyle = palette.paper;
      ctx.fillRect(0, 0, W, H);

      const outerPad = Math.max(8, Math.round(W * 0.02));
      const gap = Math.max(10, Math.round(W * 0.025));
      const leftW = Math.floor((W - 2 * outerPad - gap) * 0.52);
      const rightX = outerPad + leftW + gap;
      const rightW = W - outerPad - rightX;

      const titleH = 18;
      const planeX = outerPad;
      const planeY = outerPad + titleH;
      const planeW = leftW;
      const planeH = H - planeY - outerPad;

      /* ---------------- Left Panel: 2D Decision Surface + Noisy Moons ---------------- */
      const toSx = (x: number) =>
        planeX + ((x - MOONS_DOMAIN.xmin) / (MOONS_DOMAIN.xmax - MOONS_DOMAIN.xmin)) * planeW;
      const toSy = (y: number) =>
        planeY + planeH - ((y - MOONS_DOMAIN.ymin) / (MOONS_DOMAIN.ymax - MOONS_DOMAIN.ymin)) * planeH;
      const toWx = (sx: number) =>
        MOONS_DOMAIN.xmin + ((sx - planeX) / planeW) * (MOONS_DOMAIN.xmax - MOONS_DOMAIN.xmin);
      const toWy = (sy: number) =>
        MOONS_DOMAIN.ymin + ((planeY + planeH - sy) / planeH) * (MOONS_DOMAIN.ymax - MOONS_DOMAIN.ymin);

      ctx.save();
      ctx.font = `600 ${Math.max(10, Math.min(12, W * 0.021))}px ${palette.fontUi}`;
      ctx.fillStyle = palette.ink2;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(rt.evalMode ? t.canvas.planeEval : t.canvas.planeTrain, planeX, outerPad + titleH * 0.45);
      ctx.restore();

      const cell = Math.max(7, Math.round(planeW / 32));
      for (let sx = planeX; sx < planeX + planeW; sx += cell) {
        const cw = Math.min(cell, planeX + planeW - sx);
        for (let sy = planeY; sy < planeY + planeH; sy += cell) {
          const ch = Math.min(cell, planeY + planeH - sy);
          const [z0, z1] = rt.net.logits(toWx(sx + cw / 2), toWy(sy + ch / 2), rt.evalMode);
          const p1 = 1 / (1 + Math.exp(z0 - z1));
          const alpha = 0.09 + 0.24 * Math.abs(p1 - 0.5) * 2;
          ctx.fillStyle = withAlpha(p1 >= 0.5 ? palette.hot : palette.cold, alpha);
          ctx.fillRect(sx, sy, cw, ch);
        }
      }

      ctx.strokeStyle = palette.rule;
      ctx.lineWidth = 1;
      ctx.strokeRect(planeX, planeY, planeW, planeH);

      // Training points: class 0 = blue circle with minus, class 1 = red square with plus; flipped = outer ring
      ctx.save();
      ctx.beginPath();
      ctx.rect(planeX, planeY, planeW, planeH);
      ctx.clip();
      const ptR = Math.max(4.5, Math.min(6, planeW * 0.022));
      for (const q of rt.data.train) {
        const sx = toSx(q.x);
        const sy = toSy(q.y);
        ctx.fillStyle = q.label === 1 ? palette.hot : palette.cold;
        ctx.strokeStyle = palette.paper;
        ctx.lineWidth = 1;
        ctx.beginPath();
        if (q.label === 0) {
          ctx.arc(sx, sy, ptR, 0, Math.PI * 2);
        } else {
          ctx.rect(sx - ptR, sy - ptR, ptR * 2, ptR * 2);
        }
        ctx.fill();
        ctx.stroke();

        // Non-colour-only +/- glyph
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.4;
        ctx.lineCap = 'round';
        const g = ptR * 0.45;
        ctx.beginPath();
        ctx.moveTo(sx - g, sy);
        ctx.lineTo(sx + g, sy);
        if (q.label === 1) {
          ctx.moveTo(sx, sy - g);
          ctx.lineTo(sx, sy + g);
        }
        ctx.stroke();

        if (q.flipped) {
          ctx.beginPath();
          ctx.strokeStyle = palette.heat;
          ctx.lineWidth = 1.8;
          ctx.arc(sx, sy, ptR + 3.2, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
      ctx.restore();

      /* ---------------- Top-Right Panel: Hidden Units & Inverted Dropout Mask ---------------- */
      const maskTop = outerPad;
      const maskH = Math.floor((H - 2 * outerPad - gap) * 0.44);
      const scaleVal = rt.evalMode || rt.p === 0 ? 1 : 1 / (1 - rt.p);

      ctx.save();
      ctx.font = `600 ${Math.max(10, Math.min(11.5, W * 0.02))}px ${palette.fontUi}`;
      ctx.fillStyle = palette.ink2;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      const maskHeader =
        rt.evalMode || rt.p === 0
          ? t.canvas.maskEval
          : t.canvas.maskTrain(rt.p, scaleVal.toFixed(2));
      ctx.fillText(maskHeader, rightX, maskTop + titleH * 0.45);
      ctx.restore();

      const gridAreaY = maskTop + titleH + 2;
      const gridAreaH = maskH - titleH - 16;
      const gridGap = Math.max(8, Math.round(rightW * 0.06));
      const oneGridW = (rightW - gridGap) / 2;
      const cols = 8;
      const rows = 6;
      const cellSz = Math.min(oneGridW / cols, gridAreaH / rows);
      const dotR = Math.max(2.6, cellSz * 0.34);

      for (let l = 0; l < 2; l++) {
        const gx = rightX + l * (oneGridW + gridGap) + (oneGridW - cols * cellSz) / 2;
        const gy = gridAreaY + (gridAreaH - rows * cellSz) / 2;
        const mk = rt.net.lastMasks[l];
        let kept = 0;

        for (let j = 0; j < HIDDEN; j++) {
          const cx = gx + (j % cols + 0.5) * cellSz;
          const cy = gy + (Math.floor(j / cols) + 0.5) * cellSz;
          const active = rt.evalMode || rt.p === 0 || mk[j] > 0;
          ctx.beginPath();
          ctx.arc(cx, cy, dotR, 0, Math.PI * 2);
          if (active) {
            kept++;
            ctx.fillStyle = rt.evalMode ? palette.accent : palette.velocity;
            ctx.fill();
          } else {
            ctx.strokeStyle = palette.ink3;
            ctx.lineWidth = 1;
            ctx.stroke();
            // Cross glyph inside dropped unit so status is never colour-only
            const d = dotR * 0.55;
            ctx.beginPath();
            ctx.moveTo(cx - d, cy - d);
            ctx.lineTo(cx + d, cy + d);
            ctx.moveTo(cx - d, cy + d);
            ctx.lineTo(cx + d, cy - d);
            ctx.stroke();
          }
        }

        ctx.save();
        ctx.font = `500 ${Math.max(9.5, Math.min(11, W * 0.019))}px ${palette.fontUi}`;
        ctx.fillStyle = palette.ink3;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        const lbl = l === 0 ? t.canvas.h1 : t.canvas.h2;
        ctx.fillText(`${lbl}: ${kept}/${HIDDEN}`, gx + (cols * cellSz) / 2, gy + rows * cellSz + 3);
        ctx.restore();
      }

      /* ---------------- Bottom-Right Panel: Live Train vs Val Loss Curves ---------------- */
      const chartTop = maskTop + maskH + gap;
      const chartBottom = H - outerPad - 14;
      const chartLeft = rightX + 28;
      const chartRight = rightX + rightW - 4;
      const chartPlotTop = chartTop + titleH;
      const chartPlotH = Math.max(40, chartBottom - chartPlotTop);
      const chartPlotW = Math.max(40, chartRight - chartLeft);

      ctx.save();
      ctx.font = `600 ${Math.max(10, Math.min(11.5, W * 0.02))}px ${palette.fontUi}`;
      ctx.fillStyle = palette.ink2;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(t.canvas.lossTitle, rightX, chartTop + titleH * 0.45);
      ctx.restore();

      const maxLoss = Math.max(
        1.2,
        ...rt.history.map((h) => Math.max(h.trainLoss, h.valLoss)),
      );
      const yMax = Math.ceil(maxLoss * 4) / 4;
      const xSpan = Math.max(60, rt.epoch, 120);
      const xOf = (ep: number) => chartLeft + (ep / xSpan) * chartPlotW;
      const yOf = (loss: number) => chartBottom - (Math.min(loss, yMax) / yMax) * chartPlotH;

      // Grid lines & Y axis labels
      ctx.strokeStyle = palette.rule;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(chartLeft, chartPlotTop);
      ctx.lineTo(chartLeft, chartBottom);
      ctx.lineTo(chartRight, chartBottom);
      ctx.stroke();

      ctx.save();
      ctx.font = `500 ${Math.max(9, Math.min(10.5, W * 0.018))}px ${palette.fontUi}`;
      ctx.fillStyle = palette.ink3;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (const frac of [0, 0.5, 1]) {
        const lv = frac * yMax;
        const yy = yOf(lv);
        ctx.fillText(lv.toFixed(1), chartLeft - 4, yy);
        if (frac > 0) {
          ctx.strokeStyle = withAlpha(palette.rule, 0.55);
          ctx.beginPath();
          ctx.moveTo(chartLeft, yy);
          ctx.lineTo(chartRight, yy);
          ctx.stroke();
        }
      }
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText('0', chartLeft, chartBottom + 3);
      ctx.textAlign = 'right';
      ctx.fillText(String(xSpan), chartRight, chartBottom + 3);
      ctx.restore();

      // Curves: Train (solid cold/ink) and Val (dashed hot/accent)
      const drawSeries = (getter: (r: EpochRecord) => number, color: string, dash: number[]) => {
        if (rt.history.length < 2) {
          const r0 = rt.history[0];
          ctx.fillStyle = color;
          ctx.beginPath();
          ctx.arc(xOf(r0.epoch), yOf(getter(r0)), 3, 0, Math.PI * 2);
          ctx.fill();
          return;
        }
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.2;
        ctx.setLineDash(dash);
        ctx.beginPath();
        rt.history.forEach((rec, i) => {
          const px = xOf(rec.epoch);
          const py = yOf(getter(rec));
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
        ctx.restore();
      };

      drawSeries((r) => r.trainLoss, palette.cold, []);
      drawSeries((r) => r.valLoss, palette.hot, [5, 3]);

      // Compact inline legend in top-right of chart
      ctx.save();
      ctx.font = `600 ${Math.max(9.5, Math.min(11, W * 0.018))}px ${palette.fontUi}`;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'top';
      ctx.fillStyle = palette.cold;
      ctx.fillText(`— ${t.canvas.trainLeg}`, chartRight - 2, chartPlotTop + 2);
      ctx.fillStyle = palette.hot;
      ctx.fillText(`- - ${t.canvas.valLeg}`, chartRight - 2, chartPlotTop + 15);
      ctx.restore();
    },
    { worldWidth: 10, worldHeight: 7, animate: playing },
  );

  useEffect(() => {
    invalidate();
  }, [tick, playing, invalidate]);

  useEffect(
    () =>
      subscribeSteps(props.id, (st) => {
        setPlaying(false);
        const cur = rtRef.current!;
        const nextP = typeof st.p === 'number' ? st.p : cur.p;
        const nextEpochs = typeof st.epochs === 'number' ? st.epochs : cur.epoch;
        const nextEval = typeof st.evalMode === 'boolean' ? st.evalMode : cur.evalMode;
        rtRef.current = buildRuntime(nextP, nextEpochs, nextEval, seed);
        bump();
        if (st.play === true && motionAllowed()) {
          lastStepTimeRef.current = 0;
          setPlaying(true);
        }
      }),
    [props.id, seed],
  );

  const onChangeP = (newP: number) => {
    setPlaying(false);
    const cur = rtRef.current!;
    rtRef.current = buildRuntime(newP, 0, cur.evalMode, seed);
    bump();
  };

  const onToggleEval = (nextEval: boolean) => {
    const cur = rtRef.current!;
    cur.evalMode = nextEval;
    if (!nextEval && cur.p > 0) {
      cur.net.sampleDisplayMask(cur.p, cur.dropRand);
    }
    if (cur.p > 0) {
      markTask(`${props.id}:eval-mode`);
    }
    bump();
  };

  const onReset = () => {
    setPlaying(false);
    rtRef.current = buildRuntime(initP, initEpochs, initEval, seed);
    bump();
  };

  const onTogglePlay = () => {
    if (!playing && !motionAllowed()) {
      advance(10);
      return;
    }
    lastStepTimeRef.current = 0;
    setPlaying((v) => !v);
  };

  const scaleFactor = curEval || curP === 0 ? 1 : 1 / (1 - curP);

  const taskDefs: TaskDef[] = (props.tasks ?? [])
    .filter((id) => id in t.tasks)
    .map((id) => ({ id, label: t.tasks[id] }));

  return (
    <SimShell
      fig={props.id}
      lang={props.lang}
      label={t.aria}
      canvasRef={canvasRef}
      aspect={1.38}
      onReset={onReset}
      tasks={taskDefs}
      live={`p=${curP.toFixed(2)}, epoch=${curEpoch}, trainLoss=${latest.trainLoss.toFixed(3)}, valLoss=${latest.valLoss.toFixed(3)}, mode=${curEval ? 'eval' : 'train'}`}
      readout={
        <div class="sim-stats">
          <div class="stat">
            <span>{t.readout.train}</span>
            <strong class="q" data-testid="drop-train">
              {latest.trainLoss.toFixed(3)}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.val}</span>
            <strong class="q" data-testid="drop-val">
              {latest.valLoss.toFixed(3)}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.epoch}</span>
            <strong class="q" data-testid="drop-epoch">
              {curEpoch}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.scale}</span>
            <strong class="q" data-testid="drop-scale">
              ×{scaleFactor.toFixed(2)}
            </strong>
          </div>
        </div>
      }
      controls={
        <>
          <div class="sim-row">
            <button type="button" class="btn primary" onClick={onTogglePlay}>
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
              {t.jump20}
            </button>
          </div>
          <div class="sim-row">
            <Toggle label={t.modeTrain} on={!curEval} onChange={() => onToggleEval(false)} />
            <Toggle label={t.modeEval} on={curEval} onChange={() => onToggleEval(true)} />
          </div>
          <Slider
            label={t.pLabel}
            value={curP}
            min={0}
            max={0.7}
            step={0.05}
            format={(v) => v.toFixed(2)}
            onChange={onChangeP}
          />
        </>
      }
    />
  );
}
