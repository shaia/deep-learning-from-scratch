/**
 * Live figure 13.1a: Transformer Scaled Dot-Product Self-Attention Lab.
 * Left panel: 6x6 multi-head self-attention heatmap with exact weights in every cell
 * and hatched "−∞" badges on masked future entries when Causal Mask is enabled.
 * Right panel: Sinusoidal positional encoding heatmap (or equivariance notice when off)
 * + live variance-scaling bars comparing Scaled (1/√d_k) vs Unscaled softmax saturation.
 */

import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import {
  DEMO_TOKENS_EN,
  DEMO_TOKENS_HE,
  runDemoSelfAttention,
} from '~/dl/transformer';
import type { Lang } from '~/i18n';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { useFigureCanvas } from './core/canvas';
import { withAlpha } from './core/ink';
import SimShell, { Slider, Toggle, type TaskDef } from './core/SimShell';

export interface SelfAttentionLabProps {
  id: string;
  lang: Lang;
  head?: 0 | 1;
  scale?: boolean;
  causal?: boolean;
  usePE?: boolean;
  dkDemo?: number;
  tasks?: string[];
}

const COPY = {
  en: {
    aria: 'Interactive Transformer multi-head scaled dot-product self-attention heatmap, causal mask, and sinusoidal positional encoding visualizer',
    heads: ['Head 1 (Local syntax)', 'Head 2 (Long-range)'],
    toggles: {
      scale: 'Scale by 1/√d_k',
      causal: 'Causal mask (−∞)',
      pe: 'Positional encoding',
    },
    sliders: {
      dk: 'Head dimension d_k',
    },
    readout: {
      entropy: 'Avg entropy H',
      logitStd: 'Logit std σ',
      masked: 'Masked future cells',
    },
    canvas: {
      attnTitle: 'Self-Attention α_ij (rows = Q, cols = K)',
      peTitle: 'Sinusoidal PE(pos, d)',
      peOff: 'PE OFF → permutation-equivariant!',
      varTitle: 'Var(q·k) vs d_k',
      scaled: 'Scaled /√d_k',
      unscaled: 'Unscaled',
    },
    tasks: {
      'unscaled-collapse': 'Turn OFF “Scale by 1/√d_k” with d_k ≥ 64 and watch logit std spike and entropy collapse.',
      'causal-mask': 'Turn ON “Causal mask (−∞)” and verify all 15 future upper-triangular entries drop to 0.',
      'switch-head': 'Switch to Head 2 (with Positional encoding ON) to compare long-range vs local attention.',
    } as Record<string, string>,
  },
  he: {
    aria: 'מעבדת קשב עצמי רב-ראשים של טרנספורמר עם חלוקה ב-√d_k, מסכה סיבתית וקידוד מיקום סינוסואידלי',
    heads: ['ראש 1 (תחביר מקומי)', 'ראש 2 (טווח ארוך)'],
    toggles: {
      scale: 'נרמול ב-⁦1/√d_k⁩',
      causal: 'מסכה סיבתית (⁦−∞⁩)',
      pe: 'קידוד מיקום (⁦PE⁩)',
    },
    sliders: {
      dk: 'ממד ראש ⁦d_k⁩',
    },
    readout: {
      entropy: 'אנטרופיה ממוצעת ⁦H⁩',
      logitStd: 'סטיית לוגיט ⁦σ⁩',
      masked: 'תאי עתיד ממוסכים',
    },
    canvas: {
      attnTitle: 'קשב עצמי α_ij (שורות = Q, עמודות = K)',
      peTitle: 'קידוד מיקום PE(pos, d)',
      peOff: 'PE כבוי ← שווה-תמורה!',
      varTitle: 'שונות q·k מול d_k',
      scaled: 'מנומל /√d_k',
      unscaled: 'ללא נרמול',
    },
    tasks: {
      'unscaled-collapse': 'כבו את הנרמול ב-⁦1/√d_k⁩ עבור ⁦d_k ≥ 64⁩ וראו כיצד סטיית הלוגיט מזנקת והאנטרופיה קורסת.',
      'causal-mask': 'הפעילו את המסכה הסיבתית (⁦−∞⁩) וודאו שכל 15 תאי העתיד מעל האלכסון מתאפסים.',
      'switch-head': 'עברו לראש 2 (עם קידוד מיקום פועל) כדי להשוות קשב ארוך-טווח מול קשב מקומי.',
    } as Record<string, string>,
  },
};

export default function SelfAttentionLab(props: SelfAttentionLabProps) {
  const t = COPY[props.lang];
  const tokens = props.lang === 'he' ? DEMO_TOKENS_HE : DEMO_TOKENS_EN;

  const initHead: 0 | 1 = props.head ?? 0;
  const initScale = props.scale ?? true;
  const initCausal = props.causal ?? false;
  const initPE = props.usePE ?? true;
  const initDk = props.dkDemo ?? 64;

  const [head, setHead] = useState<0 | 1>(initHead);
  const [scale, setScale] = useState(initScale);
  const [causal, setCausal] = useState(initCausal);
  const [usePE, setUsePE] = useState(initPE);
  const [dkDemo, setDkDemo] = useState(initDk);

  const state = useMemo(
    () => runDemoSelfAttention({ head, scale, causal, usePE, dkDemo }),
    [head, scale, causal, usePE, dkDemo],
  );

  const ref = useRef({ state, head, scale, causal, usePE, dkDemo, tokens, canvas: t.canvas });
  ref.current = { state, head, scale, causal, usePE, dkDemo, tokens, canvas: t.canvas };

  const { canvasRef, invalidate } = useFigureCanvas(
    ({ ctx, view, palette }) => {
      const { state: st, head: hd, causal: isCausal, usePE: peOn, dkDemo: dk, tokens: toks, canvas: lbl } = ref.current;
      const w = view.w;
      const h = view.h;

      ctx.fillStyle = palette.paper;
      ctx.fillRect(0, 0, w, h);

      const pad = 14;
      const splitX = Math.round(w * 0.62);

      // Left panel: 6x6 Self-Attention Matrix
      ctx.fillStyle = palette.ink;
      ctx.font = `700 11px ${palette.fontUi}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(lbl.attnTitle, pad, pad);

      const n = 6;
      const labelW = 46;
      const topY = pad + 22;
      const gridAvailW = splitX - pad * 2 - labelW;
      const gridAvailH = h - topY - pad - 20;
      const cell = Math.max(22, Math.min(Math.floor(gridAvailW / n), Math.floor(gridAvailH / n)));
      const gridX = pad + labelW;
      const gridY = topY + 18;

      // Column headers (Keys)
      ctx.font = `600 10px ${palette.fontUi}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillStyle = palette.ink2;
      for (let j = 0; j < n; j++) {
        ctx.fillText(toks[j], gridX + j * cell + cell / 2, gridY - 4);
      }

      // Row headers (Queries) + Cells
      for (let i = 0; i < n; i++) {
        ctx.font = `600 10px ${palette.fontUi}`;
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillStyle = palette.ink2;
        ctx.fillText(toks[i], gridX - 6, gridY + i * cell + cell / 2);

        for (let j = 0; j < n; j++) {
          const x = gridX + j * cell;
          const y = gridY + i * cell;
          const isMasked = isCausal && j > i;
          const weight = st.weights[i][j];

          if (isMasked) {
            ctx.fillStyle = withAlpha(palette.ink2, 0.12);
            ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
            ctx.strokeStyle = withAlpha(palette.ink2, 0.45);
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(x + 3, y + cell - 3);
            ctx.lineTo(x + cell - 3, y + 3);
            ctx.stroke();

            ctx.fillStyle = palette.ink2;
            ctx.font = `600 10px ui-monospace, monospace`;
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText('−∞', x + cell / 2, y + cell / 2);
          } else {
            const alpha = Math.min(0.92, Math.max(0.06, weight * 1.15));
            const baseCol = hd === 0 ? palette.work : palette.hot;
            ctx.fillStyle = withAlpha(baseCol, alpha);
            ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);

            ctx.strokeStyle = withAlpha(palette.ink, 0.16);
            ctx.lineWidth = 1;
            ctx.strokeRect(x + 1, y + 1, cell - 2, cell - 2);

            ctx.fillStyle = alpha > 0.55 ? palette.paper : palette.ink;
            ctx.font = `600 10px ui-monospace, monospace`;
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(weight.toFixed(2), x + cell / 2, y + cell / 2);
          }
        }
      }

      // Vertical divider
      ctx.strokeStyle = withAlpha(palette.ink, 0.14);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(splitX, pad);
      ctx.lineTo(splitX, h - pad);
      ctx.stroke();

      // Right top: Positional Encoding 6x8 heatmap
      const rx = splitX + 12;
      const rw = Math.max(60, w - rx - pad);
      ctx.fillStyle = palette.ink;
      ctx.font = `700 10.5px ${palette.fontUi}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(lbl.peTitle, rx, pad, rw);

      const peTop = pad + 18;
      const peH = Math.round((h - pad * 2) * 0.42);
      if (!peOn) {
        ctx.fillStyle = withAlpha(palette.ink2, 0.1);
        ctx.fillRect(rx, peTop, rw, peH);
        ctx.strokeStyle = withAlpha(palette.ink2, 0.4);
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(rx, peTop, rw, peH);
        ctx.setLineDash([]);

        ctx.fillStyle = palette.ink2;
        ctx.font = `600 10px ${palette.fontUi}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(lbl.peOff, rx + rw / 2, peTop + peH / 2, rw - 8);
      } else {
        const dCols = 8;
        const cw = rw / dCols;
        const ch = peH / n;
        for (let pos = 0; pos < n; pos++) {
          for (let c = 0; c < dCols; c++) {
            const val = st.peMatrix[pos][c];
            const mag = Math.abs(val);
            ctx.fillStyle =
              val >= 0
                ? withAlpha(palette.work, 0.15 + 0.75 * mag)
                : withAlpha(palette.hot, 0.15 + 0.75 * mag);
            ctx.fillRect(rx + c * cw + 0.5, peTop + pos * ch + 0.5, cw - 1, ch - 1);
          }
        }
        ctx.strokeStyle = withAlpha(palette.ink, 0.2);
        ctx.strokeRect(rx, peTop, rw, peH);
      }

      // Right bottom: Scaling variance & entropy bar comparison
      const barTop = peTop + peH + 16;
      ctx.fillStyle = palette.ink;
      ctx.font = `700 10.5px ${palette.fontUi}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(`${lbl.varTitle} (d_k=${dk})`, rx, barTop, rw);

      const vs = st.varianceStats;
      const maxH = Math.log(n);
      const barY1 = barTop + 20;
      const barH = 14;
      const barW = Math.max(40, rw - 4);

      const scaledFrac = Math.min(1, vs.scaledEntropy / maxH);
      ctx.fillStyle = withAlpha(palette.work, 0.15);
      ctx.fillRect(rx, barY1, barW, barH);
      ctx.fillStyle = palette.work;
      ctx.fillRect(rx, barY1, barW * scaledFrac, barH);
      ctx.fillStyle = palette.ink;
      ctx.font = `500 9.5px ui-monospace, monospace`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(
        `${lbl.scaled}: σ=${vs.scaledStd.toFixed(2)}, H=${vs.scaledEntropy.toFixed(2)}`,
        rx,
        barY1 + barH + 3,
        barW,
      );

      const barY2 = barY1 + barH + 20;
      const unscaledFrac = Math.min(1, vs.unscaledEntropy / maxH);
      ctx.fillStyle = withAlpha(palette.hot, 0.15);
      ctx.fillRect(rx, barY2, barW, barH);
      ctx.fillStyle = palette.hot;
      ctx.fillRect(rx, barY2, barW * unscaledFrac, barH);
      ctx.fillStyle = palette.ink;
      ctx.fillText(
        `${lbl.unscaled}: σ=${vs.unscaledStd.toFixed(1)}, H=${vs.unscaledEntropy.toFixed(2)}`,
        rx,
        barY2 + barH + 3,
        barW,
      );
    },
    { worldWidth: 10, worldHeight: 7, animate: false },
  );

  useEffect(() => {
    invalidate();
  }, [head, scale, causal, usePE, dkDemo, invalidate]);

  useEffect(
    () =>
      subscribeSteps(props.id, (p) => {
        if (p.head === 0 || p.head === 1) setHead(p.head);
        if (typeof p.scale === 'boolean') setScale(p.scale);
        if (typeof p.causal === 'boolean') setCausal(p.causal);
        if (typeof p.usePE === 'boolean') setUsePE(p.usePE);
        if (typeof p.dkDemo === 'number') setDkDemo(p.dkDemo);
      }),
    [props.id],
  );

  useEffect(() => {
    if (!scale && dkDemo >= 64) markTask(`${props.id}:unscaled-collapse`);
    if (causal && state.maskedCount === 15) markTask(`${props.id}:causal-mask`);
    if (head === 1 && usePE) markTask(`${props.id}:switch-head`);
  }, [head, scale, causal, usePE, dkDemo, state.maskedCount, props.id]);

  const reset = () => {
    setHead(initHead);
    setScale(initScale);
    setCausal(initCausal);
    setUsePE(initPE);
    setDkDemo(initDk);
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
      aspect={1.32}
      onReset={reset}
      tasks={taskDefs}
      live={`head=${head + 1}, scale=${scale}, causal=${causal}, PE=${usePE}, dk=${dkDemo}, H=${state.avgEntropy.toFixed(2)}`}
      readout={
        <div class="sim-stats">
          <div class="stat">
            <span>{t.readout.entropy}</span>
            <strong class="q" data-testid="attn-entropy">
              {state.avgEntropy.toFixed(2)} nats
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.logitStd}</span>
            <strong class="q" data-testid="attn-logit-std">
              {state.logitStd.toFixed(2)}
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.masked}</span>
            <strong class="q" data-testid="attn-masked">
              {state.maskedCount}/36
            </strong>
          </div>
        </div>
      }
      controls={
        <>
          <div class="sim-row">
            {([0, 1] as const).map((hIdx) => (
              <Toggle
                key={hIdx}
                label={t.heads[hIdx]}
                on={head === hIdx}
                onChange={() => setHead(hIdx)}
              />
            ))}
          </div>
          <div class="sim-row">
            <Toggle label={t.toggles.scale} on={scale} onChange={() => setScale((v) => !v)} />
            <Toggle label={t.toggles.causal} on={causal} onChange={() => setCausal((v) => !v)} />
            <Toggle label={t.toggles.pe} on={usePE} onChange={() => setUsePE((v) => !v)} />
          </div>
          <Slider
            label={t.sliders.dk}
            min={4}
            max={256}
            step={4}
            value={dkDemo}
            format={(v) => String(v)}
            onChange={setDkDemo}
          />
        </>
      }
    />
  );
}
