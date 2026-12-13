/**
 * Live figure 14.1a: Neural Scaling Laws & IsoFLOP Compute-Optimal Allocation Lab.
 * Left panel: Pareto frontier of loss L(C) (or excess loss L − E on log–log axes) across
 * 6 orders of magnitude of FLOPs C, comparing Chinchilla optimal vs Kaplan allocation.
 * Right panel: IsoFLOP U-shaped valley at fixed compute C = 6 N D showing how model size N
 * and tokens-per-parameter D/N trade off, with Chinchilla optimum, Kaplan oversized, and
 * current user allocation markers.
 */

import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import {
  allocationFromRatio,
  CHINCHILLA_PARAMS,
  formatCount,
  lifetimeFlops,
  isoFlopCurve,
  optimalAllocation,
  paretoFrontier,
} from '~/dl/scaling';
import type { Lang } from '~/i18n';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { useFigureCanvas } from './core/canvas';
import { withAlpha } from './core/ink';
import SimShell, { Slider, Toggle, type TaskDef } from './core/SimShell';

export interface ScalingLawsLabProps {
  id: string;
  lang: Lang;
  log10C?: number;
  tokensPerParam?: number;
  subtractFloor?: boolean;
  tasks?: string[];
}

const COPY = {
  en: {
    aria: 'Interactive neural scaling laws Pareto frontier and isoFLOP valley comparing Chinchilla compute-optimal allocation against Kaplan undertrained models',
    sliders: {
      compute: 'Compute budget log₁₀(C FLOPs)',
      ratio: 'Tokens per parameter D/N',
    },
    toggleFloor: 'Subtract floor E (log–log linear)',
    presets: {
      chinchilla: 'Compute-optimal',
      kaplan: 'Kaplan-style (D/N = 2)',
      overtrain: 'Overtrained (D/N = 200)',
    },
    readout: {
      loss: 'Loss L(N, D)',
      params: 'Params N',
      tokens: 'Tokens D',
      gap: 'Wasted ΔL',
    },
    canvas: {
      leftTitle: 'Scaling frontier vs FLOPs C',
      leftTitleExcess: 'Excess loss log₁₀(L − E) vs log₁₀(C)',
      rightTitle: 'IsoFLOP valley (fixed C = 6 N D)',
      chinchilla: 'Chinchilla opt',
      kaplan: 'Kaplan',
      yours: 'You',
      floor: 'Floor E = 1.69',
      xLeft: 'log₁₀(C FLOPs)',
      xRight: 'Model size log₁₀(N) →',
    },
    tasks: {
      'chinchilla-opt': 'Tune D/N into the compute-optimal valley so wasted loss ΔL ≤ 0.005 nats.',
      'kaplan-over': 'Switch to an oversized undertrained model (D/N ≤ 3) and observe wasted loss ΔL at the same C.',
      'loglog-straight': 'Enable “Subtract floor E” to see excess loss L − E collapse into an exact power-law straight line.',
    } as Record<string, string>,
  },
  he: {
    aria: 'מעבדת חוקי קנה מידה ועמק isoFLOP המשווה הקצאת חישוב מיטבית של צ׳ינצ׳ילה מול מודלים בתת-אימון בסגנון קפלן',
    sliders: {
      compute: 'תקציב חישוב ⁦log₁₀(C FLOPs)⁩',
      ratio: 'אסימונים לפרמטר ⁦D/N⁩',
    },
    toggleFloor: 'חיסור רצפה ⁦E⁩ (קו ישר לוג–לוג)',
    presets: {
      chinchilla: 'מיטבי לחישוב',
      kaplan: 'סגנון קפלן (⁦D/N = 2⁩)',
      overtrain: 'אימון-יתר (⁦D/N = 200⁩)',
    },
    readout: {
      loss: 'הפסד ⁦L(N, D)⁩',
      params: 'פרמטרים ⁦N⁩',
      tokens: 'אסימונים ⁦D⁩',
      gap: 'בזבוז ⁦ΔL⁩',
    },
    canvas: {
      leftTitle: 'חזית קנה המידה מול FLOPs C',
      leftTitleExcess: 'הפסד עודף log₁₀(L − E) מול log₁₀(C)',
      rightTitle: 'עמק isoFLOP (חישוב קבוע C = 6 N D)',
      chinchilla: 'אופטימום צ׳ינצ׳ילה',
      kaplan: 'קפלן',
      yours: 'שלך',
      floor: 'רצפה E = 1.69',
      xLeft: 'log₁₀(C FLOPs)',
      xRight: 'גודל מודל log₁₀(N) →',
    },
    tasks: {
      'chinchilla-opt': 'כוונו את ⁦D/N⁩ לתחתית העמק המיטבי כך שבזבוז ההפסד ⁦ΔL ≤ 0.005⁩ nats.',
      'kaplan-over': 'עברו למודל ענק בתת-אימון (⁦D/N ≤ 3⁩) וראו את בזבוז ההפסד ⁦ΔL⁩ באותו תקציב ⁦C⁩.',
      'loglog-straight': 'הפעילו "חיסור רצפה E" וראו כיצד ההפסד העודף ⁦L − E⁩ מתיישר לקו חוק חזקה מדויק.',
    } as Record<string, string>,
  },
};

export default function ScalingLawsLab(props: ScalingLawsLabProps) {
  const t = COPY[props.lang];
  const initLogC = props.log10C ?? 23;
  const initRatio = props.tokensPerParam ?? 20;
  const initSub = props.subtractFloor ?? false;

  const [log10C, setLog10C] = useState(initLogC);
  const [tokensPerParam, setTokensPerParam] = useState(initRatio);
  const [subtractFloor, setSubtractFloor] = useState(initSub);
  const [served, setServed] = useState(0);

  const C = Math.pow(10, log10C);
  const frontier = useMemo(() => paretoFrontier(19, 25, 37), []);
  const iso = useMemo(() => isoFlopCurve(C, 49), [C]);
  const current = useMemo(() => allocationFromRatio(C, tokensPerParam), [C, tokensPerParam]);
  const opt = useMemo(() => optimalAllocation(C), [C]);
  const deltaL = Math.max(0, current.loss - opt.lossOpt);

  const ref = useRef({
    log10C,
    tokensPerParam,
    subtractFloor,
    frontier,
    iso,
    current,
    opt,
    canvas: t.canvas,
  });
  ref.current = { log10C, tokensPerParam, subtractFloor, frontier, iso, current, opt, canvas: t.canvas };

  const { canvasRef, invalidate } = useFigureCanvas(
    ({ ctx, view, palette }) => {
      const { log10C: lC, subtractFloor: subE, frontier: fr, iso: iv, current: cur, opt: op, canvas: lbl } = ref.current;
      const w = view.w;
      const h = view.h;
      ctx.fillStyle = palette.paper;
      ctx.fillRect(0, 0, w, h);

      const pad = 16;
      const midX = Math.round(w * 0.5);

      // ── Left panel: Pareto frontier vs log10(C) ──
      const lx0 = pad + 32;
      const lx1 = midX - 16;
      const ly0 = pad + 22;
      const ly1 = h - pad - 24;
      const lw = lx1 - lx0;
      const lh = ly1 - ly0;

      ctx.fillStyle = palette.ink;
      ctx.font = `700 10.5px ${palette.fontUi}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(subE ? lbl.leftTitleExcess : lbl.leftTitle, pad, pad - 2, midX - pad - 8);

      const mapLX = (lc: number) => lx0 + ((lc - 19) / 6) * lw;
      const yMinL = subE ? -1.4 : 1.6;
      const yMaxL = subE ? 0.3 : 3.2;
      const valToY = (lossVal: number) => {
        const yv = subE ? Math.log10(Math.max(1e-4, lossVal - CHINCHILLA_PARAMS.E)) : lossVal;
        const frac = (yv - yMinL) / (yMaxL - yMinL);
        return ly1 - Math.max(0, Math.min(1, frac)) * lh;
      };

      // Axes & grid
      ctx.strokeStyle = withAlpha(palette.ink, 0.16);
      ctx.lineWidth = 1;
      ctx.strokeRect(lx0, ly0, lw, lh);

      // Floor E dashed line (when not subtracted)
      if (!subE) {
        const ey = valToY(CHINCHILLA_PARAMS.E);
        ctx.strokeStyle = withAlpha(palette.ink2, 0.5);
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(lx0, ey);
        ctx.lineTo(lx1, ey);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = palette.ink2;
        ctx.font = `500 9px ${palette.fontUi}`;
        ctx.textAlign = 'right';
        ctx.textBaseline = 'bottom';
        ctx.fillText(lbl.floor, lx1 - 4, ey - 2);
      }

      // Vertical marker at current log10(C)
      const cx = mapLX(lC);
      ctx.strokeStyle = withAlpha(palette.ink2, 0.35);
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, ly0);
      ctx.lineTo(cx, ly1);
      ctx.stroke();
      ctx.setLineDash([]);

      // Kaplan curve (dashed hot)
      ctx.strokeStyle = palette.hot;
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      fr.forEach((pt, idx) => {
        const px = mapLX(pt.log10C);
        const py = valToY(pt.lossKaplan);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.setLineDash([]);

      // Chinchilla frontier (solid work)
      ctx.strokeStyle = palette.work;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      fr.forEach((pt, idx) => {
        const px = mapLX(pt.log10C);
        const py = valToY(pt.lossOpt);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Current allocation marker on left plot (diamond)
      const curY = valToY(cur.loss);
      ctx.fillStyle = palette.ink;
      ctx.beginPath();
      ctx.moveTo(cx, curY - 5);
      ctx.lineTo(cx + 5, curY);
      ctx.lineTo(cx, curY + 5);
      ctx.lineTo(cx - 5, curY);
      ctx.closePath();
      ctx.fill();

      // Axis ticks
      ctx.fillStyle = palette.ink2;
      ctx.font = `500 9px ui-monospace, monospace`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      for (let lc = 19; lc <= 25; lc += 2) {
        ctx.fillText(`10^${lc}`, mapLX(lc), ly1 + 3);
      }
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      const yTicks = subE ? [-1.2, -0.6, 0.0] : [1.8, 2.4, 3.0];
      for (const yt of yTicks) {
        const py = ly1 - ((yt - yMinL) / (yMaxL - yMinL)) * lh;
        ctx.fillText(yt.toFixed(1), lx0 - 4, py);
      }

      // ── Right panel: IsoFLOP Valley at fixed C ──
      const rx0 = midX + 34;
      const rx1 = w - pad;
      const ry0 = ly0;
      const ry1 = ly1;
      const rw = Math.max(60, rx1 - rx0);
      const rh = ry1 - ry0;

      ctx.fillStyle = palette.ink;
      ctx.font = `700 10.5px ${palette.fontUi}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(lbl.rightTitle, midX + 8, pad - 2, w - midX - pad);

      ctx.strokeStyle = withAlpha(palette.ink, 0.16);
      ctx.lineWidth = 1;
      ctx.strokeRect(rx0, ry0, rw, rh);

      const minLogN = Math.log10(iv.points[0].N);
      const maxLogN = Math.log10(iv.points[iv.points.length - 1].N);
      const losses = iv.points.map((p) => p.loss);
      const minL = Math.max(CHINCHILLA_PARAMS.E, Math.min(...losses) - 0.04);
      const maxL = Math.max(...losses, cur.loss) + 0.04;

      const mapRX = (nVal: number) =>
        rx0 + ((Math.log10(nVal) - minLogN) / Math.max(0.1, maxLogN - minLogN)) * rw;
      const mapRY = (lVal: number) =>
        ry1 - ((lVal - minL) / Math.max(0.05, maxL - minL)) * rh;

      // IsoFLOP U-curve
      ctx.strokeStyle = palette.work;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      iv.points.forEach((pt, idx) => {
        const px = mapRX(pt.N);
        const py = mapRY(pt.loss);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Optimal Chinchilla circle
      const optX = mapRX(op.Nopt);
      const optY = mapRY(op.lossOpt);
      ctx.fillStyle = palette.work;
      ctx.beginPath();
      ctx.arc(optX, optY, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.font = `600 9px ${palette.fontUi}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(lbl.chinchilla, optX, Math.max(ry0 + 12, optY - 7));

      // Kaplan marker (square) if within visible range
      const kapX = mapRX(iv.kaplan.N);
      const kapY = mapRY(iv.kaplan.loss);
      if (kapX >= rx0 + 4 && kapX <= rx1 - 4) {
        ctx.fillStyle = palette.hot;
        ctx.fillRect(kapX - 4, kapY - 4, 8, 8);
        ctx.textAlign = 'right';
        ctx.textBaseline = 'bottom';
        ctx.fillText(lbl.kaplan, Math.min(rx1 - 2, kapX + 12), Math.max(ry0 + 12, kapY - 6));
      }

      // User diamond marker
      const ux = Math.max(rx0 + 4, Math.min(rx1 - 4, mapRX(cur.N)));
      const uy = Math.max(ry0 + 4, Math.min(ry1 - 4, mapRY(cur.loss)));
      ctx.fillStyle = palette.ink;
      ctx.beginPath();
      ctx.moveTo(ux, uy - 6);
      ctx.lineTo(ux + 6, uy);
      ctx.lineTo(ux, uy + 6);
      ctx.lineTo(ux - 6, uy);
      ctx.closePath();
      ctx.fill();

      // Right axis labels
      ctx.fillStyle = palette.ink2;
      ctx.font = `500 9px ${palette.fontUi}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(lbl.xRight, rx0 + rw / 2, ry1 + 3);

      ctx.font = `500 9px ui-monospace, monospace`;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(minL.toFixed(2), rx0 - 4, ry1 - 4);
      ctx.fillText(maxL.toFixed(2), rx0 - 4, ry0 + 6);
    },
    { worldWidth: 10, worldHeight: 6.8, animate: false },
  );

  useEffect(() => {
    invalidate();
  }, [log10C, tokensPerParam, subtractFloor, invalidate]);

  useEffect(
    () =>
      subscribeSteps(props.id, (p) => {
        if (typeof p.log10C === 'number') setLog10C(p.log10C);
        if (typeof p.tokensPerParam === 'number') setTokensPerParam(p.tokensPerParam);
        if (typeof p.subtractFloor === 'boolean') setSubtractFloor(p.subtractFloor);
        setServed(typeof p.served === 'number' ? p.served : 0);
      }),
    [props.id],
  );

  useEffect(() => {
    if (deltaL <= 0.005) markTask(`${props.id}:chinchilla-opt`);
    if (tokensPerParam <= 3) markTask(`${props.id}:kaplan-over`);
    if (subtractFloor) markTask(`${props.id}:loglog-straight`);
  }, [deltaL, tokensPerParam, subtractFloor, props.id]);

  const reset = () => {
    setLog10C(initLogC);
    setTokensPerParam(initRatio);
    setSubtractFloor(initSub);
    setServed(0);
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
      aspect={1.38}
      onReset={reset}
      tasks={taskDefs}
      live={`log10C=${log10C}, D/N=${tokensPerParam}, N=${formatCount(current.N)}, D=${formatCount(current.D)}, L=${current.loss.toFixed(3)}`}
      readout={
        <div class="sim-stats">
          <div class="stat">
            <span>{t.readout.loss}</span>
            <strong class="q" data-testid="scale-loss">
              {current.loss.toFixed(3)}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.params}</span>
            <strong class="q" data-testid="scale-params">
              {formatCount(current.N)}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.tokens}</span>
            <strong class="q" data-testid="scale-tokens">
              {formatCount(current.D)}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.gap}</span>
            <strong class="q" data-testid="scale-gap">
              +{deltaL.toFixed(3)}
            </strong>
          </div>
          <div class="stat">
            <span>{props.lang === 'he' ? 'אימון והסקה' : 'Train + serve (FLOPs)'}</span>
            <strong dir="ltr" data-testid="scale-total">
              {lifetimeFlops(current.N, current.D, served * 1e12).toExponential(2)}
            </strong>
          </div>
        </div>
      }
      controls={
        <>
          <div class="sim-row">
            <Toggle
              label={t.presets.chinchilla}
              on={Math.abs(tokensPerParam - Math.round(opt.tokensPerParam)) <= 2}
              onChange={() => setTokensPerParam(Math.round(opt.tokensPerParam))}
            />
            <Toggle
              label={t.presets.kaplan}
              on={tokensPerParam === 2}
              onChange={() => setTokensPerParam(2)}
            />
            <Toggle
              label={t.presets.overtrain}
              on={tokensPerParam === 200}
              onChange={() => setTokensPerParam(200)}
            />
            <Toggle
              label={t.toggleFloor}
              on={subtractFloor}
              onChange={() => setSubtractFloor((v) => !v)}
            />
          </div>
          <Slider
            label={t.sliders.compute}
            min={19}
            max={24}
            step={0.5}
            value={log10C}
            format={(v) => `10^${v.toFixed(1)}`}
            onChange={setLog10C}
          />
          <Slider
            label={t.sliders.ratio}
            min={1}
            max={250}
            step={1}
            value={tokensPerParam}
            format={(v) => `${v}×`}
            onChange={setTokensPerParam}
          />
          <Slider
            label={props.lang === 'he' ? 'אסימוני הסקה בטריליונים' : 'Served tokens (trillions)'}
            min={0} max={20} step={0.25} value={served}
            format={v => String(v)} onChange={setServed}
          />
        </>
      }
    />
  );
}
