/**
 * Live figure 0.1c: Rosenblatt's perceptron learning rule in motion.
 * Toggle between linearly separable Blobs and the impossible XOR truth table, step one sample or
 * one epoch at a time, play/pause, tune learning rate η, and click on the plane to add points
 * (breaking separability by hand). Driven by lesson <Step> elements via the step bus.
 */

import { useEffect, useRef, useState } from 'preact/hooks';
import {
  accuracy,
  boundarySegment,
  makeInteractiveBlobs,
  makeXor,
  predict,
  stepUpdate,
  type Label,
  type Perceptron,
  type Point,
} from '~/dl/perceptron';
import type { Lang } from '~/i18n';
import { motionAllowed } from '~/progress/settings';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { useFigureCanvas } from './core/canvas';
import { withAlpha } from './core/ink';
import SimShell, { Slider, Toggle, type TaskDef } from './core/SimShell';

export type TrainerMode = 'blobs' | 'xor';

export interface PerceptronTrainerProps {
  id: string;
  lang: Lang;
  mode?: TrainerMode;
  lr?: number;
  epochs?: number;
  seed?: number;
  tasks?: string[];
}

const DOMAIN: Record<TrainerMode, [number, number, number, number]> = {
  blobs: [-2, 5, -2, 5],
  xor: [-0.6, 1.6, -0.6, 1.6],
};

const COPY = {
  en: {
    aria: 'Interactive perceptron learning simulation on linearly separable blobs and XOR',
    modes: { blobs: 'Blobs (separable)', xor: 'XOR (impossible)' },
    play: 'Play',
    pause: 'Pause',
    step: 'Step',
    epochBtn: '+1 epoch',
    addClass: { 0: 'Click adds: class 0', 1: 'Click adds: class 1' } as Record<Label, string>,
    lr: 'Learning rate η',
    readout: { acc: 'Accuracy', epoch: 'Epoch', updates: 'Mistakes k', weights: 'w, b' },
    tasks: {
      converge: 'On Blobs, run until the boundary reaches 100% accuracy.',
      xor: 'Switch to XOR and run at least 20 mistake updates — watch accuracy refuse to reach 100%.',
      break: 'Add a class-0 point inside the class-1 blob (click the canvas) to break separability.',
    } as Record<string, string>,
  },
  he: {
    aria: 'סימולציה אינטראקטיבית של כלל הלמידה של הפרצפטרון על עננים פרידים ועל XOR',
    modes: { blobs: 'עננים (פרידים)', xor: 'XOR (בלתי אפשרי)' },
    play: 'נגן',
    pause: 'השהה',
    step: 'צעד',
    epochBtn: 'אפוק +1',
    addClass: { 0: 'לחיצה מוסיפה: מחלקה 0', 1: 'לחיצה מוסיפה: מחלקה 1' } as Record<Label, string>,
    lr: 'קצב למידה ⁦η⁩',
    readout: { acc: 'דיוק', epoch: 'אפוק', updates: 'טעויות ⁦k⁩', weights: '⁦w, b⁩' },
    tasks: {
      converge: 'בעננים, הריצו עד שהגבול מגיע לדיוק של ⁦100%⁩.',
      xor: 'עברו אל ⁦XOR⁩ והריצו לפחות 20 עדכוני טעות — ראו שהדיוק מסרב להגיע ל-⁦100%⁩.',
      break: 'הוסיפו נקודת מחלקה 0 בתוך ענן מחלקה 1 (לחיצה על הקנבס) כדי לשבור את הפרידות.',
    } as Record<string, string>,
  },
};

interface SimState {
  mode: TrainerMode;
  lr: number;
  pts: Point[];
  model: Perceptron;
  cursor: number;
  epoch: number;
  updates: number;
  lastWrong: number;
  acc: number;
}

function buildState(mode: TrainerMode, lr: number, seed: number, fastForwardEpochs = 0): SimState {
  const pts = mode === 'blobs' ? makeInteractiveBlobs(seed) : makeXor();
  let model: Perceptron = { w0: 0, w1: 0, b: 0 };
  let cursor = 0;
  let epoch = 0;
  let updates = 0;
  let lastWrong = -1;
  const totalSteps = fastForwardEpochs * pts.length;
  for (let s = 0; s < totalSteps; s++) {
    const idx = cursor % pts.length;
    const r = stepUpdate(model, pts[idx], lr);
    model = r.next;
    lastWrong = r.wrong ? idx : -1;
    if (r.wrong) updates++;
    cursor++;
    if (cursor % pts.length === 0) epoch++;
  }
  return { mode, lr, pts, model, cursor, epoch, updates, lastWrong, acc: accuracy(model, pts) };
}

export default function PerceptronTrainer(p: PerceptronTrainerProps) {
  const t = COPY[p.lang];
  const seed = p.seed ?? 7;
  const initMode: TrainerMode = p.mode ?? 'blobs';
  const initLr = p.lr ?? 0.06;
  const initEpochs = p.epochs ?? 0;

  const [sim, setSim] = useState<SimState>(() => buildState(initMode, initLr, seed, initEpochs));
  const [playing, setPlaying] = useState(false);
  const [clickLabel, setClickLabel] = useState<Label>(0);

  const simRef = useRef(sim);
  simRef.current = sim;
  const playingRef = useRef(playing);
  playingRef.current = playing;
  const lastStepTimeRef = useRef(0);

  const advance = (count: number) => {
    setSim((cur) => {
      if (cur.pts.length === 0) return cur;
      let model = cur.model;
      let cursor = cur.cursor;
      let epoch = cur.epoch;
      let updates = cur.updates;
      let lastWrong = cur.lastWrong;
      for (let i = 0; i < count; i++) {
        const idx = cursor % cur.pts.length;
        const r = stepUpdate(model, cur.pts[idx], cur.lr);
        model = r.next;
        lastWrong = r.wrong ? idx : -1;
        if (r.wrong) updates++;
        cursor++;
        if (cursor % cur.pts.length === 0) epoch++;
      }
      const acc = accuracy(model, cur.pts);
      return { ...cur, model, cursor, epoch, updates, lastWrong, acc };
    });
  };

  // Stop autoplay automatically once Blobs reach 100% accuracy; record task achievements
  useEffect(() => {
    if (sim.mode === 'blobs' && sim.acc === 1 && sim.updates > 0) {
      markTask(`${p.id}:converge`);
      if (playing) setPlaying(false);
    }
    if (sim.mode === 'xor' && sim.updates >= 20) markTask(`${p.id}:xor`);
  }, [sim.mode, sim.acc, sim.updates, playing, p.id]);

  const pad = 28;
  const geom = (mode: TrainerMode, w: number, h: number) => {
    const [xmin, xmax, ymin, ymax] = DOMAIN[mode];
    return {
      toSx: (x: number) => pad + ((x - xmin) / (xmax - xmin)) * (w - 2 * pad),
      toSy: (y: number) => h - pad - ((y - ymin) / (ymax - ymin)) * (h - 2 * pad),
      toWx: (sx: number) => xmin + ((sx - pad) / (w - 2 * pad)) * (xmax - xmin),
      toWy: (sy: number) => ymin + ((h - pad - sy) / (h - 2 * pad)) * (ymax - ymin),
    };
  };

  const { canvasRef, invalidate, viewRef } = useFigureCanvas(
    ({ ctx, view, palette, t: now }) => {
      if (playingRef.current && now - lastStepTimeRef.current >= 0.11) {
        lastStepTimeRef.current = now;
        advance(1);
      }
      const s = simRef.current;
      const { toSx, toSy, toWx, toWy } = geom(s.mode, view.w, view.h);
      const [xmin, xmax, ymin, ymax] = DOMAIN[s.mode];

      ctx.fillStyle = palette.paper;
      ctx.fillRect(0, 0, view.w, view.h);

      // Decision half-plane tint
      const cell = 11;
      for (let sx = pad; sx < view.w - pad; sx += cell) {
        for (let sy = pad; sy < view.h - pad; sy += cell) {
          const out = predict(s.model, toWx(sx + cell / 2), toWy(sy + cell / 2));
          ctx.fillStyle = withAlpha(out === 1 ? palette.hot : palette.cold, 0.13);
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
      if (oy >= pad && oy <= view.h - pad) {
        ctx.moveTo(pad, oy);
        ctx.lineTo(view.w - pad, oy);
      }
      if (ox >= pad && ox <= view.w - pad) {
        ctx.moveTo(ox, pad);
        ctx.lineTo(ox, view.h - pad);
      }
      ctx.stroke();

      // Boundary line z = 0 clipped inside frame
      const seg = boundarySegment(s.model, xmin, xmax, ymin, ymax);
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
        ctx.restore();
      }

      // Data points with +/- glyphs so meaning is never colour-only
      for (let i = 0; i < s.pts.length; i++) {
        const pt = s.pts[i];
        const sx = toSx(pt.x0);
        const sy = toSy(pt.x1);
        const ok = predict(s.model, pt.x0, pt.x1) === pt.y;
        const r = s.mode === 'xor' ? 11 : 7;

        ctx.beginPath();
        ctx.fillStyle = pt.y === 1 ? palette.hot : palette.cold;
        ctx.arc(sx, sy, r, 0, Math.PI * 2);
        ctx.fill();

        // Glyph (+ for class 1, − for class 0)
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.6;
        ctx.lineCap = 'round';
        const g = r * 0.45;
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
          ctx.arc(sx, sy, r + 3.5, 0, Math.PI * 2);
          ctx.stroke();
        }
        if (i === s.lastWrong) {
          ctx.beginPath();
          ctx.strokeStyle = palette.heat;
          ctx.lineWidth = 3;
          ctx.arc(sx, sy, r + 6.5, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
    },
    { worldWidth: 7, worldHeight: 7, animate: playing },
  );

  useEffect(() => {
    invalidate();
  }, [sim, invalidate]);

  useEffect(
    () =>
      subscribeSteps(p.id, (st) => {
        setPlaying(false);
        const mode: TrainerMode = st.mode === 'xor' ? 'xor' : st.mode === 'blobs' ? 'blobs' : simRef.current.mode;
        const lr = typeof st.lr === 'number' ? st.lr : simRef.current.lr;
        const epochs = typeof st.epochs === 'number' ? st.epochs : 0;
        setSim(buildState(mode, lr, seed, epochs));
        if (st.play === true && motionAllowed()) {
          lastStepTimeRef.current = 0;
          setPlaying(true);
        }
      }),
    [p.id, seed],
  );

  const onPointerDown = (ev: PointerEvent) => {
    const el = canvasRef.current;
    const view = viewRef.current;
    if (!el || !view) return;
    const rect = el.getBoundingClientRect();
    const sx = ((ev.clientX - rect.left) / rect.width) * view.w;
    const sy = ((ev.clientY - rect.top) / rect.height) * view.h;
    if (sx < pad || sx > view.w - pad || sy < pad || sy > view.h - pad) return;
    const { toWx, toWy } = geom(sim.mode, view.w, view.h);
    const label: Label = ev.shiftKey ? (clickLabel === 0 ? 1 : 0) : clickLabel;
    const newPt: Point = { x0: toWx(sx), x1: toWy(sy), y: label };
    setSim((cur) => {
      const pts = [...cur.pts, newPt];
      return { ...cur, pts, acc: accuracy(cur.model, pts) };
    });
    markTask(`${p.id}:break`);
  };

  const switchMode = (m: TrainerMode) => {
    setPlaying(false);
    setSim(buildState(m, sim.lr, seed, 0));
  };

  const reset = () => {
    setPlaying(false);
    setSim(buildState(initMode, initLr, seed, initEpochs));
  };

  const togglePlay = () => {
    if (!playing && !motionAllowed()) {
      advance(1);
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
      cursor="crosshair"
      onReset={reset}
      onPointerDown={onPointerDown}
      tasks={taskDefs}
      live={`${sim.mode}: epoch ${sim.epoch}, updates ${sim.updates}, accuracy ${(sim.acc * 100).toFixed(0)}%`}
      readout={
        <div class="sim-stats">
          <div class="stat">
            <span>{t.readout.acc}</span>
            <strong class="q" data-testid="trainer-acc">
              {(sim.acc * 100).toFixed(0)}%
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.epoch}</span>
            <strong class="q" data-testid="trainer-epoch">
              {sim.epoch}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.updates}</span>
            <strong class="q" data-testid="trainer-updates">
              {sim.updates}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.weights}</span>
            <strong class="q">
              ({sim.model.w0.toFixed(2)}, {sim.model.w1.toFixed(2)}), {sim.model.b.toFixed(2)}
            </strong>
          </div>
        </div>
      }
      controls={
        <>
          <div class="sim-row">
            <Toggle label={t.modes.blobs} on={sim.mode === 'blobs'} onChange={() => switchMode('blobs')} />
            <Toggle label={t.modes.xor} on={sim.mode === 'xor'} onChange={() => switchMode('xor')} />
          </div>
          <div class="sim-row">
            <button type="button" class="btn primary" onClick={togglePlay}>
              {playing ? t.pause : t.play}
            </button>
            <button type="button" class="btn" onClick={() => { setPlaying(false); advance(1); }}>
              {t.step}
            </button>
            <button type="button" class="btn" onClick={() => { setPlaying(false); advance(sim.pts.length); }}>
              {t.epochBtn}
            </button>
            <Toggle
              label={t.addClass[clickLabel]}
              on={clickLabel === 1}
              onChange={(on) => setClickLabel(on ? 1 : 0)}
            />
          </div>
          <Slider
            label={t.lr}
            value={sim.lr}
            min={0.01}
            max={0.5}
            step={0.01}
            format={(v) => v.toFixed(2)}
            onChange={(lr) => setSim((cur) => ({ ...cur, lr }))}
          />
        </>
      }
    />
  );
}
