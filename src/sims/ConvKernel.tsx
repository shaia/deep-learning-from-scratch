/**
 * Live figure 3.1a: 2D convolution kernel sliding across an image.
 * Shows the 28×28 input grid with its active 5×5 receptive-field patch, the 5×5 signed kernel
 * (with explicit numeric weights so sign is never colour-only), and the 24×24 output feature map
 * lighting up cell by cell. Supports hand-crafted kernels, the 6 actual conv1 filters learned by
 * LeNet-5 on MNIST (from src/dl/lenetFilters.json), digit/bars presets, Play/Pause, Step,
 * row/col scrubbing, direct canvas click/drag, and <Step> subscription.
 */

import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import {
  IMAGE_PRESETS,
  KERNEL_PRESETS,
  convolveGrid2D,
  type ImagePresetId,
  type KernelPresetId,
} from '~/dl/conv';
import type { Lang } from '~/i18n';
import { motionAllowed } from '~/progress/settings';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { useFigureCanvas } from './core/canvas';
import { withAlpha } from './core/ink';
import SimShell, { Slider, Toggle, type TaskDef } from './core/SimShell';

export interface ConvKernelProps {
  id: string;
  lang: Lang;
  kernel?: KernelPresetId;
  image?: ImagePresetId;
  pos?: number;
  tasks?: string[];
}

const IMG = 28;
const KS = 5;
const OUT = IMG - KS + 1; // 24
const TOTAL = OUT * OUT; // 576

const HAND_KERNELS: readonly KernelPresetId[] = ['vertical', 'horizontal', 'blur', 'sharpen'];
const LEARNED_KERNELS: readonly KernelPresetId[] = [
  'learned1',
  'learned2',
  'learned3',
  'learned4',
  'learned5',
  'learned6',
];
const IMAGES: readonly ImagePresetId[] = ['digit7', 'digit4', 'digit0', 'bars'];

const isKernelId = (v: unknown): v is KernelPresetId =>
  typeof v === 'string' && v in KERNEL_PRESETS;
const isImageId = (v: unknown): v is ImagePresetId =>
  typeof v === 'string' && v in IMAGE_PRESETS;

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

const COPY = {
  en: {
    aria: 'Interactive 2D convolution simulation showing a 28 by 28 input image, a 5 by 5 kernel, and the 24 by 24 output feature map',
    inputLabel: 'Input 28×28',
    kernelLabel: 'Kernel 5×5 (K)',
    outLabel: 'Feature map 24×24',
    signLegend: '+ warm / − cool',
    play: 'Play',
    pause: 'Pause',
    step: 'Step',
    row: 'Row u',
    col: 'Col v',
    cellLabel: 'Output cell (u, v)',
    valLabel: 'Dot product Σ',
    kernelReadout: 'Kernel',
    images: {
      digit7: 'Digit 7',
      digit4: 'Digit 4',
      digit0: 'Digit 0',
      bars: 'Bars',
    } as Record<ImagePresetId, string>,
    kernels: {
      vertical: 'Vertical edge',
      horizontal: 'Horizontal edge',
      blur: 'Box blur',
      sharpen: 'Sharpen',
      learned1: 'Learned #1',
      learned2: 'Learned #2',
      learned3: 'Learned #3',
      learned4: 'Learned #4',
      learned5: 'Learned #5',
      learned6: 'Learned #6',
    } as Record<KernelPresetId, string>,
    tasks: {
      edge: 'Compare Vertical edge and Horizontal edge on the same image — see which strokes light up.',
      learned: 'Switch to one of LeNet-5’s real Learned #1–#6 filters and inspect its oriented response.',
      inspect: 'Click or drag on the input or feature map (or scrub Row/Col) to inspect a single dot product.',
    } as Record<string, string>,
  },
  he: {
    aria: 'סימולציה אינטראקטיבית של קונבולוציה דו-ממדית המציגה תמונת קלט 28 על 28, גרעין 5 על 5 ומפת מאפיינים 24 על 24',
    inputLabel: 'קלט 28×28',
    kernelLabel: 'גרעין 5×5 (K)',
    outLabel: 'מפת מאפיינים 24×24',
    signLegend: '+ חם / − קר',
    play: 'נגן',
    pause: 'השהה',
    step: 'צעד',
    row: 'שורה ⁦u⁩',
    col: 'עמודה ⁦v⁩',
    cellLabel: 'תא פלט ⁦(u, v)⁩',
    valLabel: 'מכפלה סקלרית ⁦Σ⁩',
    kernelReadout: 'גרעין',
    images: {
      digit7: 'ספרה 7',
      digit4: 'ספרה 4',
      digit0: 'ספרה 0',
      bars: 'פסים',
    } as Record<ImagePresetId, string>,
    kernels: {
      vertical: 'קצה אנכי',
      horizontal: 'קצה אופקי',
      blur: 'טשטוש ממוצע',
      sharpen: 'חידוד',
      learned1: 'נלמד #1',
      learned2: 'נלמד #2',
      learned3: 'נלמד #3',
      learned4: 'נלמד #4',
      learned5: 'נלמד #5',
      learned6: 'נלמד #6',
    } as Record<KernelPresetId, string>,
    tasks: {
      edge: 'השוו בין „קצה אנכי” לבין „קצה אופקי” על אותה תמונה — ראו אילו משיכות נדלקות.',
      learned: 'עברו לאחד המסננים האמיתיים שלמד ⁦LeNet-5⁩ (נלמד #1–#6) ובחנו את המבנה שלו.',
      inspect: 'לחצו או גררו על הקלט או על מפת המאפיינים (או הזיזו שורה/עמודה) כדי לבדוק מכפלה סקלרית בודדת.',
    } as Record<string, string>,
  },
};

interface Layout {
  inX: number;
  inY: number;
  cellIn: number;
  kX: number;
  kY: number;
  cellK: number;
  outX: number;
  outY: number;
  cellOut: number;
  topY: number;
}

function computeLayout(w: number, h: number): Layout {
  const padX = Math.max(10, w * 0.025);
  const topY = Math.max(26, h * 0.14);
  const botPad = Math.max(24, h * 0.13);
  const availH = Math.max(60, h - topY - botPad);
  const gap = Math.max(12, w * 0.045);
  const availW = Math.max(120, w - 2 * padX - 2 * gap);

  // Input (1.0), Kernel (0.72), Feature map (1.0)
  const unit = Math.min(availH, availW / 2.72);
  const inSize = unit;
  const kSize = unit * 0.72;
  const outSize = unit;

  const totalW = inSize + gap + kSize + gap + outSize;
  const startX = (w - totalW) / 2;

  const inX = startX;
  const inY = topY + (availH - inSize) / 2;
  const kX = inX + inSize + gap;
  const kY = topY + (availH - kSize) / 2;
  const outX = kX + kSize + gap;
  const outY = topY + (availH - outSize) / 2;

  return {
    inX,
    inY,
    cellIn: inSize / IMG,
    kX,
    kY,
    cellK: kSize / KS,
    outX,
    outY,
    cellOut: outSize / OUT,
    topY,
  };
}

export default function ConvKernel(p: ConvKernelProps) {
  const t = COPY[p.lang];
  const initKernel: KernelPresetId = p.kernel ?? 'vertical';
  const initImage: ImagePresetId = p.image ?? 'digit7';
  const initPos = clamp(p.pos ?? 10 * OUT + 17, 0, TOTAL - 1);

  const [kernelId, setKernelId] = useState<KernelPresetId>(initKernel);
  const [imageId, setImageId] = useState<ImagePresetId>(initImage);
  const [pos, setPos] = useState<number>(initPos);
  const [playing, setPlaying] = useState<boolean>(false);

  const fmap = useMemo(
    () => convolveGrid2D(IMAGE_PRESETS[imageId], KERNEL_PRESETS[kernelId]),
    [imageId, kernelId],
  );
  const fmax = useMemo(() => {
    let m = 1e-9;
    for (const row of fmap) for (const v of row) if (Math.abs(v) > m) m = Math.abs(v);
    return m;
  }, [fmap]);

  const stateRef = useRef({ kernelId, imageId, pos, playing, fmap, fmax });
  stateRef.current = { kernelId, imageId, pos, playing, fmap, fmax };
  const draggingRef = useRef(false);
  const lastTickRef = useRef(0);
  const seenEdgesRef = useRef<Set<string>>(new Set([initKernel]));

  const u = Math.floor(pos / OUT);
  const v = pos % OUT;
  const currentVal = fmap[u][v];

  const selectKernel = (k: KernelPresetId, fromUser = true) => {
    setKernelId(k);
    if (fromUser) {
      if (k === 'vertical' || k === 'horizontal') {
        seenEdgesRef.current.add(k);
        if (seenEdgesRef.current.has('vertical') && seenEdgesRef.current.has('horizontal')) {
          markTask(`${p.id}:edge`);
        }
      }
      if (k.startsWith('learned')) markTask(`${p.id}:learned`);
    }
  };

  const { canvasRef, invalidate, viewRef } = useFigureCanvas(
    ({ ctx, view, palette, t: now }) => {
      const s = stateRef.current;
      if (s.playing && now - lastTickRef.current >= 0.045) {
        lastTickRef.current = now;
        setPos((cur) => (cur + 1) % TOTAL);
      }

      const lay = computeLayout(view.w, view.h);
      const curU = Math.floor(s.pos / OUT);
      const curV = s.pos % OUT;
      const img = IMAGE_PRESETS[s.imageId];
      const k = KERNEL_PRESETS[s.kernelId];

      ctx.fillStyle = palette.paper;
      ctx.fillRect(0, 0, view.w, view.h);

      // Panel headers
      const headerFont = `600 ${Math.max(10, Math.min(12.5, view.w * 0.02))}px ${palette.fontUi}`;
      ctx.font = headerFont;
      ctx.fillStyle = palette.ink2;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(t.inputLabel, lay.inX + (IMG * lay.cellIn) / 2, lay.inY - 6);
      ctx.fillText(t.kernelLabel, lay.kX + (KS * lay.cellK) / 2, lay.kY - 6);
      ctx.fillText(t.outLabel, lay.outX + (OUT * lay.cellOut) / 2, lay.outY - 6);

      // 1) Input 28×28 image grid
      for (let r = 0; r < IMG; r++) {
        for (let c = 0; c < IMG; c++) {
          const val = img[r][c];
          if (val > 0.005) {
            ctx.fillStyle = withAlpha(palette.ink, val * 0.88);
            ctx.fillRect(lay.inX + c * lay.cellIn, lay.inY + r * lay.cellIn, lay.cellIn + 0.3, lay.cellIn + 0.3);
          }
        }
      }
      ctx.strokeStyle = palette.rule;
      ctx.lineWidth = 1;
      ctx.strokeRect(lay.inX, lay.inY, IMG * lay.cellIn, IMG * lay.cellIn);

      // Sliding 5×5 receptive-field patch box on input
      const patchX = lay.inX + curV * lay.cellIn;
      const patchY = lay.inY + curU * lay.cellIn;
      const patchW = KS * lay.cellIn;
      ctx.fillStyle = withAlpha(palette.accent, 0.14);
      ctx.fillRect(patchX, patchY, patchW, patchW);
      ctx.strokeStyle = palette.accent;
      ctx.lineWidth = 2;
      ctx.strokeRect(patchX, patchY, patchW, patchW);

      // Connector lines: patch -> kernel -> output cell
      const outCellX = lay.outX + curV * lay.cellOut;
      const outCellY = lay.outY + curU * lay.cellOut;
      ctx.save();
      ctx.strokeStyle = withAlpha(palette.accent, 0.45);
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(patchX + patchW, patchY);
      ctx.lineTo(lay.kX, lay.kY);
      ctx.moveTo(patchX + patchW, patchY + patchW);
      ctx.lineTo(lay.kX, lay.kY + KS * lay.cellK);
      ctx.moveTo(lay.kX + KS * lay.cellK, lay.kY + (KS * lay.cellK) / 2);
      ctx.lineTo(outCellX, outCellY + lay.cellOut / 2);
      ctx.stroke();
      ctx.restore();

      // 2) Kernel 5×5 grid (diverging colour + explicit signed values so never colour-only)
      let kmax = 1e-9;
      for (const row of k) for (const val of row) if (Math.abs(val) > kmax) kmax = Math.abs(val);
      const showNums = lay.cellK >= 17;
      const numFont = `600 ${Math.max(8, Math.min(10.5, lay.cellK * 0.34))}px ui-monospace, Menlo, monospace`;

      for (let pr = 0; pr < KS; pr++) {
        for (let pq = 0; pq < KS; pq++) {
          const val = k[pr][pq];
          const norm = Math.min(1, Math.abs(val) / kmax);
          const cx = lay.kX + pq * lay.cellK;
          const cy = lay.kY + pr * lay.cellK;
          ctx.fillStyle = withAlpha(val >= 0 ? palette.hot : palette.cold, 0.14 + 0.68 * norm);
          ctx.fillRect(cx, cy, lay.cellK, lay.cellK);
          ctx.strokeStyle = withAlpha(palette.rule, 0.7);
          ctx.lineWidth = 0.75;
          ctx.strokeRect(cx, cy, lay.cellK, lay.cellK);

          if (showNums) {
            ctx.font = numFont;
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillStyle = norm > 0.6 ? '#ffffff' : palette.ink;
            const txt = Math.abs(val) < 0.045 ? '0' : val.toFixed(1).replace('-0.0', '0');
            ctx.fillText(txt, cx + lay.cellK / 2, cy + lay.cellK / 2 + 0.5);
          }
        }
      }
      ctx.strokeStyle = palette.ink3;
      ctx.lineWidth = 1.2;
      ctx.strokeRect(lay.kX, lay.kY, KS * lay.cellK, KS * lay.cellK);

      // Sign legend below kernel
      ctx.font = `500 ${Math.max(9, Math.min(11, view.w * 0.017))}px ${palette.fontUi}`;
      ctx.fillStyle = palette.ink2;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(t.signLegend, lay.kX + (KS * lay.cellK) / 2, lay.kY + KS * lay.cellK + 7);

      // 3) Output 24×24 feature map
      const still = !motionAllowed();
      const showFull = still || !s.playing;
      for (let i = 0; i < TOTAL; i++) {
        const uu = Math.floor(i / OUT);
        const vv = i % OUT;
        const val = s.fmap[uu][vv];
        const norm = Math.min(1, Math.abs(val) / s.fmax);
        if (norm < 0.01) continue;
        const alphaScale = showFull || i <= s.pos ? 0.92 : 0.18;
        ctx.fillStyle = withAlpha(val >= 0 ? palette.hot : palette.cold, norm * alphaScale);
        ctx.fillRect(
          lay.outX + vv * lay.cellOut,
          lay.outY + uu * lay.cellOut,
          lay.cellOut + 0.3,
          lay.cellOut + 0.3,
        );
      }
      ctx.strokeStyle = palette.rule;
      ctx.lineWidth = 1;
      ctx.strokeRect(lay.outX, lay.outY, OUT * lay.cellOut, OUT * lay.cellOut);

      // Active output cell highlight + sign indicator
      ctx.strokeStyle = palette.accent;
      ctx.lineWidth = 2.2;
      ctx.strokeRect(outCellX - 0.5, outCellY - 0.5, lay.cellOut + 1, lay.cellOut + 1);
    },
    { worldWidth: 6.4, worldHeight: 3.1, animate: playing },
  );

  useEffect(() => {
    invalidate();
  }, [kernelId, imageId, pos, playing, invalidate]);

  useEffect(
    () =>
      subscribeSteps(p.id, (st) => {
        setPlaying(false);
        if (isKernelId(st.kernel)) setKernelId(st.kernel);
        if (isImageId(st.image)) setImageId(st.image);
        if (typeof st.pos === 'number') {
          setPos(clamp(Math.round(st.pos), 0, TOTAL - 1));
        } else if (Array.isArray(st.pos) && st.pos.length === 2) {
          const r = clamp(Math.round(Number(st.pos[0]) || 0), 0, OUT - 1);
          const c = clamp(Math.round(Number(st.pos[1]) || 0), 0, OUT - 1);
          setPos(r * OUT + c);
        }
        if (st.play === true && motionAllowed()) {
          lastTickRef.current = 0;
          setPlaying(true);
        }
      }),
    [p.id],
  );

  const hitTestAndSetPos = (ev: PointerEvent) => {
    const el = canvasRef.current;
    const view = viewRef.current;
    if (!el || !view) return;
    const rect = el.getBoundingClientRect();
    const x = ((ev.clientX - rect.left) / rect.width) * view.w;
    const y = ((ev.clientY - rect.top) / rect.height) * view.h;
    const lay = computeLayout(view.w, view.h);

    let nextU = -1;
    let nextV = -1;
    if (
      x >= lay.inX &&
      x < lay.inX + IMG * lay.cellIn &&
      y >= lay.inY &&
      y < lay.inY + IMG * lay.cellIn
    ) {
      nextU = clamp(Math.floor((y - lay.inY) / lay.cellIn) - 2, 0, OUT - 1);
      nextV = clamp(Math.floor((x - lay.inX) / lay.cellIn) - 2, 0, OUT - 1);
    } else if (
      x >= lay.outX &&
      x < lay.outX + OUT * lay.cellOut &&
      y >= lay.outY &&
      y < lay.outY + OUT * lay.cellOut
    ) {
      nextU = clamp(Math.floor((y - lay.outY) / lay.cellOut), 0, OUT - 1);
      nextV = clamp(Math.floor((x - lay.outX) / lay.cellOut), 0, OUT - 1);
    }
    if (nextU >= 0 && nextV >= 0) {
      setPlaying(false);
      setPos(nextU * OUT + nextV);
      markTask(`${p.id}:inspect`);
    }
  };

  const onPointerDown = (ev: PointerEvent) => {
    draggingRef.current = true;
    hitTestAndSetPos(ev);
  };
  const onPointerMove = (ev: PointerEvent) => {
    if (draggingRef.current) hitTestAndSetPos(ev);
  };
  const onPointerUp = () => {
    draggingRef.current = false;
  };

  const reset = () => {
    setPlaying(false);
    setKernelId(initKernel);
    setImageId(initImage);
    setPos(initPos);
  };

  const togglePlay = () => {
    if (!playing && !motionAllowed()) {
      setPos((cur) => (cur + 1) % TOTAL);
      return;
    }
    lastTickRef.current = 0;
    setPlaying((cur) => !cur);
  };

  const taskDefs: TaskDef[] = (p.tasks ?? [])
    .filter((id) => id in t.tasks)
    .map((id) => ({ id, label: t.tasks[id] }));

  const signedVal = `${currentVal >= 0 ? '+' : ''}${currentVal.toFixed(2)}`;

  return (
    <SimShell
      fig={p.id}
      lang={p.lang}
      label={t.aria}
      canvasRef={canvasRef}
      aspect={1.95}
      cursor="crosshair"
      onReset={reset}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      tasks={taskDefs}
      live={`${t.kernels[kernelId]} on ${t.images[imageId]}: cell (${u}, ${v}), dot product ${signedVal}`}
      readout={
        <>
          <span>
            {t.cellLabel}:{' '}
            <b class="q" data-testid="conv-cell">
              ({u}, {v})
            </b>
          </span>
          <span>
            {t.valLabel}:{' '}
            <b class="q" data-testid="conv-val">
              {signedVal}
            </b>
          </span>
          <span>
            {t.kernelReadout}: <b>{t.kernels[kernelId]}</b>
          </span>
        </>
      }
      controls={
        <>
          <div class="group">
            {IMAGES.map((imgId) => (
              <Toggle
                key={imgId}
                label={t.images[imgId]}
                on={imageId === imgId}
                onChange={() => setImageId(imgId)}
              />
            ))}
          </div>
          <div class="group">
            {HAND_KERNELS.map((kId) => (
              <Toggle
                key={kId}
                label={t.kernels[kId]}
                on={kernelId === kId}
                onChange={() => selectKernel(kId, true)}
              />
            ))}
          </div>
          <div class="group">
            {LEARNED_KERNELS.map((kId) => (
              <Toggle
                key={kId}
                label={t.kernels[kId]}
                on={kernelId === kId}
                onChange={() => selectKernel(kId, true)}
              />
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
                setPos((cur) => (cur + 1) % TOTAL);
                markTask(`${p.id}:inspect`);
              }}
            >
              {t.step}
            </button>
          </div>
          <Slider
            label={t.row}
            value={u}
            min={0}
            max={OUT - 1}
            step={1}
            format={(val) => String(val)}
            onChange={(nextU) => {
              setPlaying(false);
              setPos(nextU * OUT + v);
              markTask(`${p.id}:inspect`);
            }}
          />
          <Slider
            label={t.col}
            value={v}
            min={0}
            max={OUT - 1}
            step={1}
            format={(val) => String(val)}
            onChange={(nextV) => {
              setPlaying(false);
              setPos(u * OUT + nextV);
              markTask(`${p.id}:inspect`);
            }}
          />
        </>
      }
    />
  );
}
