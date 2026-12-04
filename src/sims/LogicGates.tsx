/**
 * Live figure 0.1a: McCulloch–Pitts threshold neuron as logic gates (AND, OR, NOT, NAND, and the
 * impossible XOR). Toggle presets or tune w0, w1, b directly with sliders; steps in the lesson
 * drive the gate and weights via the step bus.
 */

import { useEffect, useRef, useState } from 'preact/hooks';
import { GATES, accuracy, boundarySegment, preactivation, predict, type GateId, type Perceptron } from '~/dl/perceptron';
import type { Lang } from '~/i18n';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { useFigureCanvas } from './core/canvas';
import { arrow, withAlpha } from './core/ink';
import SimShell, { Slider, Toggle, type TaskDef } from './core/SimShell';

export interface LogicGatesProps {
  id: string;
  lang: Lang;
  gate?: GateId;
  w0?: number;
  w1?: number;
  b?: number;
  tasks?: string[];
}

const DOMAIN: [number, number, number, number] = [-0.45, 1.45, -0.45, 1.45];

const COPY = {
  en: {
    aria: 'Interactive McCulloch–Pitts threshold neuron showing decision boundary and truth-table outputs',
    gateLabels: { and: 'AND', or: 'OR', not: 'NOT', nand: 'NAND', xor: 'XOR' } as Record<GateId, string>,
    sliders: { w0: 'Weight w₀', w1: 'Weight w₁', b: 'Bias b' },
    readout: { eq: 'Boundary', acc: 'Gate match', sep: 'Separable', stuck: 'Not separable (max 3/4)' },
    tasks: {
      or: 'Switch to OR and check how shifting b from −1.5 to −0.5 changes the firing region.',
      nand: 'Wire NAND with the sliders (or preset) until all 4 corners match: 4/4.',
      xor: 'Switch to XOR and move the sliders: try to match all four corners at once.',
    } as Record<string, string>,
  },
  he: {
    aria: 'נוירון סף אינטראקטיבי של מקאלוך-פיטס המציג את גבול ההחלטה ואת טבלת האמת',
    gateLabels: { and: 'AND', or: 'OR', not: 'NOT', nand: 'NAND', xor: 'XOR' } as Record<GateId, string>,
    sliders: { w0: 'משקולת ⁦w₀⁩', w1: 'משקולת ⁦w₁⁩', b: 'הטיה ⁦b⁩' },
    readout: { eq: 'גבול ההחלטה', acc: 'התאמה לשער', sep: 'פריד לינארית', stuck: 'לא פריד (לכל היותר 3/4)' },
    tasks: {
      or: 'עברו אל ⁦OR⁩ וראו כיצד הזזת ⁦b⁩ מ-⁦−1.5⁩ אל ⁦−0.5⁩ מזיזה את אזור הירי.',
      nand: 'כוונו את ⁦NAND⁩ בעזרת המחוונים (או הקביעה המוכנה) עד שכל 4 הפינות מתאימות: ⁦4/4⁩.',
      xor: 'עברו אל ⁦XOR⁩ והזיזו את המחוונים: נסו להתאים את כל ארבע הפינות יחד.',
    } as Record<string, string>,
  },
};

export default function LogicGates(p: LogicGatesProps) {
  const t = COPY[p.lang];
  const initGate: GateId = p.gate ?? 'and';
  const initModel: Perceptron = {
    w0: p.w0 ?? GATES[initGate].model.w0,
    w1: p.w1 ?? GATES[initGate].model.w1,
    b: p.b ?? GATES[initGate].model.b,
  };

  const [gate, setGateState] = useState<GateId>(initGate);
  const [model, setModel] = useState<Perceptron>(initModel);
  const [xorTried, setXorTried] = useState(false);

  const stateRef = useRef({ gate, model });
  stateRef.current = { gate, model };

  const spec = GATES[gate];
  const acc = accuracy(model, spec.points);
  const matched = Math.round(acc * spec.points.length);

  const { canvasRef, invalidate } = useFigureCanvas(
    ({ ctx, view, palette }) => {
      const { gate: g, model: m } = stateRef.current;
      const gSpec = GATES[g];
      const pad = 30;
      const [xmin, xmax, ymin, ymax] = DOMAIN;
      const toSx = (x: number) => pad + ((x - xmin) / (xmax - xmin)) * (view.w - 2 * pad);
      const toSy = (y: number) => view.h - pad - ((y - ymin) / (ymax - ymin)) * (view.h - 2 * pad);
      const toWx = (sx: number) => xmin + ((sx - pad) / (view.w - 2 * pad)) * (xmax - xmin);
      const toWy = (sy: number) => ymin + ((view.h - pad - sy) / (view.h - 2 * pad)) * (ymax - ymin);

      ctx.fillStyle = palette.paper;
      ctx.fillRect(0, 0, view.w, view.h);

      // Tinted decision half-planes
      const cell = 10;
      for (let sx = pad; sx < view.w - pad; sx += cell) {
        for (let sy = pad; sy < view.h - pad; sy += cell) {
          const wx = toWx(sx + cell / 2);
          const wy = toWy(sy + cell / 2);
          const out = predict(m, wx, wy);
          ctx.fillStyle = withAlpha(out === 1 ? palette.hot : palette.cold, 0.13);
          ctx.fillRect(sx, sy, cell, cell);
        }
      }

      // Plot frame and axes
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

      // Axis ticks at 0 and 1
      ctx.font = `500 12px ${palette.fontUi}`;
      ctx.fillStyle = palette.ink2;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText('0', toSx(0), oy + 6);
      ctx.fillText('1', toSx(1), oy + 6);
      ctx.fillText('x₀', view.w - pad + 12, oy - 6);
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText('1', ox - 7, toSy(1));
      ctx.fillText('x₁', ox - 6, pad - 12);

      // Decision boundary z = 0 clipped inside plot box
      const seg = boundarySegment(m, xmin, xmax, ymin, ymax);
      if (seg) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(pad, pad, view.w - 2 * pad, view.h - 2 * pad);
        ctx.clip();
        ctx.strokeStyle = palette.accent;
        ctx.lineWidth = 2.8;
        ctx.beginPath();
        ctx.moveTo(toSx(seg[0][0]), toSy(seg[0][1]));
        ctx.lineTo(toSx(seg[1][0]), toSy(seg[1][1]));
        ctx.stroke();

        // Small normal arrow showing the direction w points (toward firing)
        const mx = (seg[0][0] + seg[1][0]) / 2;
        const my = (seg[0][1] + seg[1][1]) / 2;
        const wn = Math.hypot(m.w0, m.w1);
        if (wn > 0.05) {
          const sx1 = toSx(mx);
          const sy1 = toSy(my);
          const sx2 = toSx(mx + (m.w0 / wn) * 0.28);
          const sy2 = toSy(my + (m.w1 / wn) * 0.28);
          arrow(ctx, sx1, sy1, sx2, sy2, { color: palette.work, width: 2.2, head: 8 });
        }
        ctx.restore();
      }

      // Truth-table points: fill = target class, glyph = target (0/1), ring if predicted wrong
      for (const pt of gSpec.points) {
        const sx = toSx(pt.x0);
        const sy = toSy(pt.x1);
        const yhat = predict(m, pt.x0, pt.x1);
        const ok = yhat === pt.y;
        const z = preactivation(m, pt.x0, pt.x1);

        ctx.beginPath();
        ctx.fillStyle = pt.y === 1 ? palette.hot : palette.cold;
        ctx.arc(sx, sy, 13, 0, Math.PI * 2);
        ctx.fill();

        if (!ok) {
          ctx.beginPath();
          ctx.strokeStyle = palette.heat;
          ctx.lineWidth = 3;
          ctx.setLineDash([4, 3]);
          ctx.arc(sx, sy, 18, 0, Math.PI * 2);
          ctx.stroke();
          ctx.setLineDash([]);
        }

        ctx.fillStyle = '#ffffff';
        ctx.font = `700 13px ${palette.fontUi}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(String(pt.y), sx, sy + 0.5);

        ctx.fillStyle = palette.ink2;
        ctx.font = `500 11px ${palette.fontUi}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        ctx.fillText(`z=${z.toFixed(1)}`, sx, sy + 18);
      }
    },
    { worldWidth: 2, worldHeight: 2, animate: false },
  );

  useEffect(() => {
    invalidate();
  }, [gate, model, invalidate]);

  useEffect(
    () =>
      subscribeSteps(p.id, (st) => {
        const nextGate = (typeof st.gate === 'string' && st.gate in GATES ? st.gate : stateRef.current.gate) as GateId;
        const base = GATES[nextGate].model;
        setGateState(nextGate);
        setModel({
          w0: typeof st.w0 === 'number' ? st.w0 : base.w0,
          w1: typeof st.w1 === 'number' ? st.w1 : base.w1,
          b: typeof st.b === 'number' ? st.b : base.b,
        });
      }),
    [p.id],
  );

  // Task completion checks
  useEffect(() => {
    if (gate === 'or' && acc === 1) markTask(`${p.id}:or`);
    if (gate === 'nand' && acc === 1) markTask(`${p.id}:nand`);
    if (gate === 'xor' && xorTried) markTask(`${p.id}:xor`);
  }, [gate, acc, xorTried, p.id]);

  const selectGate = (g: GateId) => {
    setGateState(g);
    setModel({ ...GATES[g].model });
    if (g === 'xor') setXorTried(false);
  };

  const updateParam = (key: keyof Perceptron, value: number) => {
    setModel((cur) => ({ ...cur, [key]: value }));
    if (gate === 'xor') setXorTried(true);
  };

  const reset = () => {
    setGateState(initGate);
    setModel({ ...initModel });
    setXorTried(false);
  };

  const taskDefs: TaskDef[] = (p.tasks ?? [])
    .filter((id) => id in t.tasks)
    .map((id) => ({ id, label: t.tasks[id] }));

  const signStr = (v: number) => (v >= 0 ? `+ ${v.toFixed(1)}` : `− ${Math.abs(v).toFixed(1)}`);
  const eqText = `${model.w0.toFixed(1)}x₀ ${signStr(model.w1)}x₁ ${signStr(model.b)} = 0`;

  return (
    <SimShell
      fig={p.id}
      lang={p.lang}
      label={t.aria}
      canvasRef={canvasRef}
      aspect={1.18}
      onReset={reset}
      tasks={taskDefs}
      live={`${t.gateLabels[gate]}: ${matched}/${spec.points.length}, ${eqText}`}
      readout={
        <div class="sim-stats">
          <div class="stat">
            <span>{t.readout.acc}</span>
            <strong class="q" data-testid="gate-match">
              {matched}/{spec.points.length}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.eq}</span>
            <strong class="q">{eqText}</strong>
          </div>
          <div class="stat">
            <span>{spec.separable ? t.readout.sep : t.readout.stuck}</span>
          </div>
        </div>
      }
      controls={
        <>
          <div class="sim-row">
            {(['and', 'or', 'not', 'nand', 'xor'] as GateId[]).map((g) => (
              <Toggle key={g} label={t.gateLabels[g]} on={gate === g} onChange={() => selectGate(g)} />
            ))}
          </div>
          <Slider
            label={t.sliders.w0}
            value={model.w0}
            min={-2}
            max={2}
            step={0.1}
            format={(v) => v.toFixed(1)}
            onChange={(v) => updateParam('w0', v)}
          />
          <Slider
            label={t.sliders.w1}
            value={model.w1}
            min={-2}
            max={2}
            step={0.1}
            format={(v) => v.toFixed(1)}
            onChange={(v) => updateParam('w1', v)}
          />
          <Slider
            label={t.sliders.b}
            value={model.b}
            min={-2.5}
            max={2.5}
            step={0.1}
            format={(v) => v.toFixed(1)}
            onChange={(v) => updateParam('b', v)}
          />
        </>
      }
    />
  );
}
