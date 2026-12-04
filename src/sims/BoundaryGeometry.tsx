/**
 * Live figure 0.1b: Geometry of z = w·x + b.
 * Drag the tip of the weight vector w (boundary normal) and the probe point x, or slide the bias b.
 * Shows the half-planes, the perpendicular boundary z = 0, a right-angle square at the foot,
 * and the signed perpendicular distance d = z / ‖w‖.
 */

import { useEffect, useRef, useState } from 'preact/hooks';
import { boundaryFoot, boundarySegment, preactivation, signedDistance, weightNorm, type Perceptron } from '~/dl/perceptron';
import type { Lang } from '~/i18n';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { useFigureCanvas } from './core/canvas';
import { arrow, withAlpha } from './core/ink';
import SimShell, { Slider, type TaskDef } from './core/SimShell';

export interface BoundaryGeometryProps {
  id: string;
  lang: Lang;
  w0?: number;
  w1?: number;
  b?: number;
  px?: number;
  py?: number;
  tasks?: string[];
}

const DOMAIN: [number, number, number, number] = [-5, 5, -5, 5];
const MIN_NORM = 0.4;

const COPY = {
  en: {
    aria: 'Interactive geometry of a linear decision boundary: drag the weight vector w and probe point x',
    bias: 'Bias b',
    readout: { w: 'Normal w', b: 'Bias b', z: 'Pre-activation z', dist: 'Signed distance z/‖w‖', sidePos: 'Fires (ŷ = 1)', sideNeg: 'Silent (ŷ = 0)' },
    tasks: {
      rotate: 'Drag the tip of w (or use arrow keys) and watch the boundary rotate at a right angle to it.',
      shift: 'Move the bias slider b away from 0 to slide the boundary off the origin without rotating it.',
      cross: 'Drag the probe x across the boundary until z flips sign.',
    } as Record<string, string>,
  },
  he: {
    aria: 'גאומטריה אינטראקטיבית של גבול החלטה לינארי: גררו את וקטור המשקולות w ואת נקודת הבדיקה x',
    bias: 'הטיה ⁦b⁩',
    readout: { w: 'נורמל ⁦w⁩', b: 'הטיה ⁦b⁩', z: 'קדם-אקטיבציה ⁦z⁩', dist: 'מרחק מכוון ⁦z/‖w‖⁩', sidePos: 'יורה (⁦ŷ = 1⁩)', sideNeg: 'שקט (⁦ŷ = 0⁩)' },
    tasks: {
      rotate: 'גררו את קצה ⁦w⁩ (או השתמשו במקשי החצים) וראו שגבול ההחלטה מסתובב תמיד במאונך אליו.',
      shift: 'הזיזו את מחוון ההטיה ⁦b⁩ הרחק מ-0 כדי להחליק את הקו מהראשית בלי לסובב אותו.',
      cross: 'גררו את נקודת הבדיקה ⁦x⁩ מעבר לגבול עד שהסימן של ⁦z⁩ מתהפך.',
    } as Record<string, string>,
  },
};

export default function BoundaryGeometry(p: BoundaryGeometryProps) {
  const t = COPY[p.lang];
  const init = {
    w0: p.w0 ?? 2.5,
    w1: p.w1 ?? 1.5,
    b: p.b ?? 0,
    px: p.px ?? -1.5,
    py: p.py ?? 2.2,
  };

  const [w0, setW0] = useState(init.w0);
  const [w1, setW1] = useState(init.w1);
  const [b, setB] = useState(init.b);
  const [px, setPx] = useState(init.px);
  const [py, setPy] = useState(init.py);

  const dragRef = useRef<'w' | 'p' | null>(null);
  const initSignRef = useRef(Math.sign(preactivation({ w0: init.w0, w1: init.w1, b: init.b }, init.px, init.py)));
  const stateRef = useRef({ w0, w1, b, px, py });
  stateRef.current = { w0, w1, b, px, py };

  const model: Perceptron = { w0, w1, b };
  const z = preactivation(model, px, py);
  const nw = weightNorm(model);
  const dist = signedDistance(model, px, py);

  const pad = 28;
  const geom = (w: number, h: number) => {
    const [xmin, xmax, ymin, ymax] = DOMAIN;
    return {
      toSx: (x: number) => pad + ((x - xmin) / (xmax - xmin)) * (w - 2 * pad),
      toSy: (y: number) => h - pad - ((y - ymin) / (ymax - ymin)) * (h - 2 * pad),
      toWx: (sx: number) => xmin + ((sx - pad) / (w - 2 * pad)) * (xmax - xmin),
      toWy: (sy: number) => ymin + ((h - pad - sy) / (h - 2 * pad)) * (ymax - ymin),
    };
  };

  const { canvasRef, invalidate, viewRef } = useFigureCanvas(
    ({ ctx, view, palette }) => {
      const s = stateRef.current;
      const m: Perceptron = { w0: s.w0, w1: s.w1, b: s.b };
      const { toSx, toSy, toWx, toWy } = geom(view.w, view.h);
      const [xmin, xmax, ymin, ymax] = DOMAIN;

      ctx.fillStyle = palette.paper;
      ctx.fillRect(0, 0, view.w, view.h);

      // Tinted half-planes
      const cell = 11;
      for (let sx = pad; sx < view.w - pad; sx += cell) {
        for (let sy = pad; sy < view.h - pad; sy += cell) {
          const wx = toWx(sx + cell / 2);
          const wy = toWy(sy + cell / 2);
          const pos = preactivation(m, wx, wy) >= 0;
          ctx.fillStyle = withAlpha(pos ? palette.hot : palette.cold, 0.12);
          ctx.fillRect(sx, sy, cell, cell);
        }
      }

      // Frame & axes
      ctx.strokeStyle = palette.rule;
      ctx.lineWidth = 1;
      ctx.strokeRect(pad, pad, view.w - 2 * pad, view.h - 2 * pad);
      const ox = toSx(0);
      const oy = toSy(0);
      ctx.strokeStyle = palette.ink3;
      ctx.beginPath();
      ctx.moveTo(pad, oy);
      ctx.lineTo(view.w - pad, oy);
      ctx.moveTo(ox, pad);
      ctx.lineTo(ox, view.h - pad);
      ctx.stroke();

      // Axis labels
      ctx.font = `500 12px ${palette.fontUi}`;
      ctx.fillStyle = palette.ink2;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText('x₀', view.w - pad + 11, oy - 6);
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText('x₁', ox - 6, pad - 11);

      ctx.save();
      ctx.beginPath();
      ctx.rect(pad, pad, view.w - 2 * pad, view.h - 2 * pad);
      ctx.clip();

      // Boundary z = 0
      const seg = boundarySegment(m, xmin, xmax, ymin, ymax);
      if (seg) {
        ctx.strokeStyle = palette.accent;
        ctx.lineWidth = 2.8;
        ctx.beginPath();
        ctx.moveTo(toSx(seg[0][0]), toSy(seg[0][1]));
        ctx.lineTo(toSx(seg[1][0]), toSy(seg[1][1]));
        ctx.stroke();
      }

      // Perpendicular segment from probe x to its foot on the boundary
      const [fx, fy] = boundaryFoot(m, s.px, s.py);
      const [psx, psy] = [toSx(s.px), toSy(s.py)];
      const [fsx, fsy] = [toSx(fx), toSy(fy)];
      ctx.strokeStyle = palette.heat;
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(psx, psy);
      ctx.lineTo(fsx, fsy);
      ctx.stroke();
      ctx.setLineDash([]);

      // Right-angle corner mark at the foot when probe is not right on the line
      const segLen = Math.hypot(psx - fsx, psy - fsy);
      if (segLen > 14) {
        const ux = (psx - fsx) / segLen;
        const uy = (psy - fsy) / segLen;
        const tx = -uy;
        const ty = ux;
        const r = 9;
        ctx.strokeStyle = palette.heat;
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.moveTo(fsx + ux * r, fsy + uy * r);
        ctx.lineTo(fsx + (ux + tx) * r, fsy + (uy + ty) * r);
        ctx.lineTo(fsx + tx * r, fsy + ty * r);
        ctx.stroke();
      }

      // Weight vector w from the origin
      const [wsx, wsy] = [toSx(s.w0), toSy(s.w1)];
      arrow(ctx, ox, oy, wsx, wsy, { color: palette.work, width: 3, head: 11 });
      ctx.fillStyle = palette.work;
      ctx.font = `700 14px ${palette.fontUi}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'bottom';
      ctx.fillText('w', wsx + 8, wsy - 4);

      // Probe point x
      const onPos = preactivation(m, s.px, s.py) >= 0;
      ctx.beginPath();
      ctx.fillStyle = onPos ? palette.hot : palette.cold;
      ctx.arc(psx, psy, 7.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = palette.ink;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(psx, psy, 11, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = palette.ink;
      ctx.font = `700 13px ${palette.fontUi}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText('x', psx + 12, psy + 4);

      ctx.restore();
    },
    { worldWidth: 10, worldHeight: 10, animate: false },
  );

  useEffect(() => {
    invalidate();
  }, [w0, w1, b, px, py, invalidate]);

  useEffect(
    () =>
      subscribeSteps(p.id, (st) => {
        if (typeof st.w0 === 'number') setW0(st.w0);
        if (typeof st.w1 === 'number') setW1(st.w1);
        if (typeof st.b === 'number') setB(st.b);
        if (typeof st.px === 'number') setPx(st.px);
        if (typeof st.py === 'number') setPy(st.py);
      }),
    [p.id],
  );

  const canvasCoords = (ev: PointerEvent): [number, number] | null => {
    const el = canvasRef.current;
    const view = viewRef.current;
    if (!el || !view) return null;
    const rect = el.getBoundingClientRect();
    return [((ev.clientX - rect.left) / rect.width) * view.w, ((ev.clientY - rect.top) / rect.height) * view.h];
  };

  const onPointerDown = (ev: PointerEvent) => {
    const pos = canvasCoords(ev);
    const view = viewRef.current;
    if (!pos || !view) return;
    const { toSx, toSy } = geom(view.w, view.h);
    const [sx, sy] = pos;
    const dw = (sx - toSx(w0)) ** 2 + (sy - toSy(w1)) ** 2;
    const dp = (sx - toSx(px)) ** 2 + (sy - toSy(py)) ** 2;
    const grab = 26 * 26;
    if (dw <= grab && dw <= dp) dragRef.current = 'w';
    else if (dp <= grab) dragRef.current = 'p';
    else return;
    canvasRef.current?.setPointerCapture(ev.pointerId);
    ev.preventDefault();
  };

  const onPointerMove = (ev: PointerEvent) => {
    const kind = dragRef.current;
    if (!kind) return;
    const pos = canvasCoords(ev);
    const view = viewRef.current;
    if (!pos || !view) return;
    const { toWx, toWy } = geom(view.w, view.h);
    const [xmin, xmax, ymin, ymax] = DOMAIN;
    const cx = Math.max(xmin + 0.1, Math.min(xmax - 0.1, toWx(pos[0])));
    const cy = Math.max(ymin + 0.1, Math.min(ymax - 0.1, toWy(pos[1])));
    if (kind === 'w') {
      const n = Math.hypot(cx, cy);
      if (n < MIN_NORM) {
        setW0(MIN_NORM);
        setW1(0);
      } else {
        setW0(cx);
        setW1(cy);
      }
      markTask(`${p.id}:rotate`);
    } else {
      setPx(cx);
      setPy(cy);
      const sgn = Math.sign(preactivation({ w0, w1, b }, cx, cy));
      if (sgn !== 0 && sgn !== initSignRef.current) markTask(`${p.id}:cross`);
    }
  };

  const onPointerUp = (ev: PointerEvent) => {
    if (!dragRef.current) return;
    dragRef.current = null;
    if (canvasRef.current?.hasPointerCapture(ev.pointerId)) canvasRef.current.releasePointerCapture(ev.pointerId);
  };

  const onKeyDown = (ev: KeyboardEvent) => {
    const delta = 0.25;
    if (ev.key === 'ArrowRight') {
      setW0((v) => Math.min(4.8, v + delta));
      markTask(`${p.id}:rotate`);
      ev.preventDefault();
    } else if (ev.key === 'ArrowLeft') {
      setW0((v) => Math.max(-4.8, v - delta));
      markTask(`${p.id}:rotate`);
      ev.preventDefault();
    } else if (ev.key === 'ArrowUp') {
      setW1((v) => Math.min(4.8, v + delta));
      markTask(`${p.id}:rotate`);
      ev.preventDefault();
    } else if (ev.key === 'ArrowDown') {
      setW1((v) => Math.max(-4.8, v - delta));
      markTask(`${p.id}:rotate`);
      ev.preventDefault();
    }
  };

  const onBias = (v: number) => {
    setB(v);
    if (Math.abs(v) >= 0.8) markTask(`${p.id}:shift`);
  };

  const reset = () => {
    setW0(init.w0);
    setW1(init.w1);
    setB(init.b);
    setPx(init.px);
    setPy(init.py);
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
      cursor="grab"
      touchAction="none"
      onReset={reset}
      onKeyDown={onKeyDown}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      tasks={taskDefs}
      live={`w=(${w0.toFixed(2)}, ${w1.toFixed(2)}), b=${b.toFixed(2)}, z=${z.toFixed(2)}, d=${dist.toFixed(2)}`}
      readout={
        <div class="sim-stats">
          <div class="stat">
            <span>{t.readout.w}</span>
            <strong class="q">
              ({w0.toFixed(2)}, {w1.toFixed(2)})
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.z}</span>
            <strong class="q" data-testid="geom-z">
              {z >= 0 ? '+' : '−'}
              {Math.abs(z).toFixed(2)}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.dist}</span>
            <strong class="q" data-testid="geom-dist">
              {dist >= 0 ? '+' : '−'}
              {Math.abs(dist).toFixed(2)}
            </strong>
          </div>
          <div class="stat">
            <span>‖w‖ = {nw.toFixed(2)}</span>
            <strong>{z >= 0 ? t.readout.sidePos : t.readout.sideNeg}</strong>
          </div>
        </div>
      }
      controls={
        <Slider
          label={t.bias}
          value={b}
          min={-6}
          max={6}
          step={0.1}
          format={(v) => (v >= 0 ? `+${v.toFixed(1)}` : `−${Math.abs(v).toFixed(1)}`)}
          onChange={onBias}
        />
      }
    />
  );
}
