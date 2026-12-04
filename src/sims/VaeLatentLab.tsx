/**
 * Live figure 16.1a: VAE → Variational Lossy Autoencoder (VLAE) 2D Latent Space & ELBO Lab.
 * Left panel: 2D latent space (z_1, z_2) displaying standard normal prior N(0, I) 1σ & 2σ rings,
 * four class posterior ellipses q_φ(z | x_c) = N(μ_c, diag(σ_c²)) with reparameterized samples
 * z = μ + σ ⊙ ε, exposing deterministic AE holes (β=0), Vanilla VAE packing, Full-AR posterior
 * collapse (D_KL → 0), and VLAE global-code rescue.
 * Right panel: Rate–Distortion ELBO bar breakdown (Distortion + KL Rate = −ELBO).
 */

import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import { simulateVaeLatent, type VaeDecoderMode } from '~/dl/vae';
import type { Lang } from '~/i18n';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { useFigureCanvas } from './core/canvas';
import { withAlpha } from './core/ink';
import SimShell, { Slider, Toggle, type TaskDef } from './core/SimShell';

export interface VaeLatentLabProps {
  id: string;
  lang: Lang;
  mode?: VaeDecoderMode;
  beta?: number;
  tasks?: string[];
}

const COPY = {
  en: {
    aria: 'Interactive 2D VAE and Variational Lossy Autoencoder latent space showing prior contours, posterior ellipses, reparameterized samples, posterior collapse, and ELBO rate-distortion bars',
    modes: {
      vanilla: 'Vanilla VAE',
      vlae: 'VLAE (Local AR)',
      full_ar: 'Full AR (Collapse!)',
    } as Record<VaeDecoderMode, string>,
    sliders: {
      beta: 'KL weight β',
    },
    resample: 'Resample ε ~ N(0, I)',
    readout: {
      kl: 'KL Rate D_KL',
      recon: 'Distortion −E[log p(x|z)]',
      elbo: 'ELBO L(x)',
    },
    canvas: {
      leftTitle: '2D Latent space: prior N(0, I) vs q_φ(z | x)',
      rightTitle: '−ELBO = Distortion + KL Rate',
      prior: 'Prior N(0, I)',
      distortion: 'Distortion',
      rate: 'KL Rate',
      total: '−ELBO',
      badges: {
        holes: 'β=0: AE latent holes!',
        balanced: 'Smooth VAE latent code',
        vlae: 'VLAE: global code + sharp AR',
        collapsed: 'POSTERIOR COLLAPSE (z ignored!)',
      },
    },
    tasks: {
      'ae-holes': 'Set β = 0 (deterministic autoencoder limit) and observe clusters scatter outside N(0, I) leaving holes.',
      'posterior-collapse': 'Switch to Full AR (Collapse!) at β = 1 and watch all 4 posteriors collapse onto N(0, I) with D_KL ≈ 0.',
      'vlae-rescue': 'Switch to VLAE (Local AR) at β = 1 to restore informative latent clusters alongside low distortion.',
    } as Record<string, string>,
  },
  he: {
    aria: 'מעבדת מרחב חבוי דו-ממדי של VAE ו-VLAE המציגה את פריור N(0, I), אליפסות פוסטריור, דגימות פרמטריזציה מחדש, קריסת פוסטריור ועמודות ELBO',
    modes: {
      vanilla: 'VAE תקני',
      vlae: 'VLAE (מפענח AR מקומי)',
      full_ar: 'AR מלא (קריסה!)',
    } as Record<VaeDecoderMode, string>,
    sliders: {
      beta: 'משקל KL ⁦β⁩',
    },
    resample: 'דגימה מחדש ⁦ε ~ N(0, I)⁩',
    readout: {
      kl: 'קצב ⁦D_KL⁩',
      recon: 'עיוות ⁦−E[log p(x|z)]⁩',
      elbo: '⁦ELBO L(x)⁩',
    },
    canvas: {
      leftTitle: 'מרחב חבוי 2D: פריור N(0, I) מול q_φ(z | x)',
      rightTitle: '−ELBO = עיוות + קצב KL',
      prior: 'פריור N(0, I)',
      distortion: 'עיוות',
      rate: 'קצב KL',
      total: '−ELBO',
      badges: {
        holes: 'β=0: חורים במרחב החבוי!',
        balanced: 'מרחב חבוי חלק (VAE)',
        vlae: 'VLAE: קוד גלובלי + AR מקומי',
        collapsed: 'קריסת פוסטריור (z מוזנח!)',
      },
    },
    tasks: {
      'ae-holes': 'קבעו ⁦β = 0⁩ (גבול מקודד אוטומטי דטרמיניסטי) וראו כיצד האשכולות מתפזרים מחוץ ל-⁦N(0, I)⁩ ומשאירים חורים.',
      'posterior-collapse': 'עברו ל-AR מלא (קריסה!) ב-⁦β = 1⁩ וראו את 4 הפוסטריורים קורסים על ⁦N(0, I)⁩ עם ⁦D_KL ≈ 0⁩.',
      'vlae-rescue': 'עברו ל-VLAE (מפענח AR מקומי) ב-⁦β = 1⁩ להצלת אשכולות גלובליים אינפורמטיביים לצד עיוות נמוך.',
    } as Record<string, string>,
  },
};

export default function VaeLatentLab(props: VaeLatentLabProps) {
  const t = COPY[props.lang];
  const initMode: VaeDecoderMode = props.mode ?? 'vanilla';
  const initBeta = props.beta ?? 1.0;

  const [mode, setMode] = useState<VaeDecoderMode>(initMode);
  const [beta, setBeta] = useState(initBeta);
  const [seed, setSeed] = useState(2013);

  const state = useMemo(() => simulateVaeLatent(mode, beta, seed), [mode, beta, seed]);

  const ref = useRef({ state, canvas: t.canvas });
  ref.current = { state, canvas: t.canvas };

  const { canvasRef, invalidate } = useFigureCanvas(
    ({ ctx, view, palette }) => {
      const { state: st, canvas: lbl } = ref.current;
      const w = view.w;
      const h = view.h;
      ctx.fillStyle = palette.paper;
      ctx.fillRect(0, 0, w, h);

      const pad = 14;
      const splitX = Math.round(w * 0.62);

      // ── Left panel: 2D Latent Space (z1, z2) in [-3.4, 3.4] ──
      ctx.fillStyle = palette.ink;
      ctx.font = `700 10.5px ${palette.fontUi}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(lbl.leftTitle, pad, pad - 2, splitX - 2 * pad);

      const boxTop = pad + 20;
      const boxSize = Math.min(splitX - 2 * pad, h - boxTop - pad - 18);
      const boxX = pad + Math.round((splitX - 2 * pad - boxSize) / 2);
      const boxY = boxTop;
      const cx = boxX + boxSize / 2;
      const cy = boxY + boxSize / 2;
      const scale = (boxSize / 2) / 3.4;

      ctx.strokeStyle = withAlpha(palette.ink, 0.16);
      ctx.lineWidth = 1;
      ctx.strokeRect(boxX, boxY, boxSize, boxSize);

      // Coordinate axes
      ctx.strokeStyle = withAlpha(palette.ink, 0.14);
      ctx.beginPath();
      ctx.moveTo(boxX, cy);
      ctx.lineTo(boxX + boxSize, cy);
      ctx.moveTo(cx, boxY);
      ctx.lineTo(cx, boxY + boxSize);
      ctx.stroke();

      // Standard normal prior N(0, I) 1σ and 2σ dashed rings
      ctx.strokeStyle = withAlpha(palette.ink2, 0.45);
      ctx.setLineDash([4, 3]);
      for (const r of [1, 2]) {
        ctx.beginPath();
        ctx.arc(cx, cy, r * scale, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.setLineDash([]);

      ctx.fillStyle = palette.ink2;
      ctx.font = `500 9px ${palette.fontUi}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(lbl.prior, boxX + 4, boxY + 3);

      // Posterior ellipses + reparameterized samples
      const clusterCols = [palette.work, palette.hot, palette.cold, palette.ink];
      st.clusters.forEach((cl, idx) => {
        const col = clusterCols[idx % clusterCols.length];
        const mx = cx + cl.mu[0] * scale;
        const my = cy - cl.mu[1] * scale;
        const rx = Math.max(4, cl.sigma[0] * scale * 1.4);
        const ry = Math.max(4, cl.sigma[1] * scale * 1.4);

        ctx.fillStyle = withAlpha(col, 0.18);
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.ellipse(mx, my, rx, ry, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        // Reparameterized sample dots
        ctx.fillStyle = withAlpha(col, 0.8);
        for (const [z1, z2] of cl.samples) {
          const sx = cx + z1 * scale;
          const sy = cy - z2 * scale;
          if (sx >= boxX + 2 && sx <= boxX + boxSize - 2 && sy >= boxY + 2 && sy <= boxY + boxSize - 2) {
            ctx.beginPath();
            ctx.arc(sx, sy, 2.2, 0, Math.PI * 2);
            ctx.fill();
          }
        }

        // Class letter badge (non-color accessibility)
        ctx.fillStyle = palette.ink;
        ctx.font = `700 10px ui-monospace, monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(cl.id, mx, my);
      });

      // Status pill below box
      ctx.fillStyle = st.status === 'collapsed' || st.status === 'holes' ? palette.hot : palette.work;
      ctx.font = `700 10px ${palette.fontUi}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(lbl.badges[st.status], cx, boxY + boxSize + 4, boxSize + 10);

      // Divider
      ctx.strokeStyle = withAlpha(palette.ink, 0.14);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(splitX, pad);
      ctx.lineTo(splitX, h - pad);
      ctx.stroke();

      // ── Right panel: Rate-Distortion ELBO bars ──
      const rx0 = splitX + 14;
      const rw = Math.max(70, w - rx0 - pad);
      ctx.fillStyle = palette.ink;
      ctx.font = `700 10.5px ${palette.fontUi}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(lbl.rightTitle, rx0, pad - 2, rw);

      const chartTop = pad + 26;
      const chartH = h - chartTop - pad - 26;
      const maxVal = 9.0;
      const items = [
        { name: lbl.distortion, val: st.reconNll, col: palette.cold },
        { name: lbl.rate, val: st.avgKL, col: palette.hot },
        { name: lbl.total, val: -st.elbo, col: palette.work },
      ];
      const barW = Math.min(34, (rw - 18) / 3);
      const gap = (rw - 3 * barW) / 4;

      items.forEach((it, i) => {
        const bx = rx0 + gap + i * (barW + gap);
        const bh = Math.min(chartH, (it.val / maxVal) * chartH);
        const by = chartTop + chartH - bh;

        ctx.fillStyle = withAlpha(it.col, 0.8);
        ctx.fillRect(bx, by, barW, bh);
        ctx.strokeStyle = palette.ink;
        ctx.lineWidth = 0.8;
        ctx.strokeRect(bx, by, barW, bh);

        ctx.fillStyle = palette.ink;
        ctx.font = `700 9.5px ui-monospace, monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillText(it.val.toFixed(2), bx + barW / 2, by - 3);

        ctx.fillStyle = palette.ink2;
        ctx.font = `600 9px ${palette.fontUi}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        ctx.fillText(it.name, bx + barW / 2, chartTop + chartH + 5, barW + gap);
      });
    },
    { worldWidth: 10, worldHeight: 6.8, animate: false },
  );

  useEffect(() => {
    invalidate();
  }, [mode, beta, seed, invalidate]);

  useEffect(
    () =>
      subscribeSteps(props.id, (p) => {
        if (p.mode === 'vanilla' || p.mode === 'vlae' || p.mode === 'full_ar') setMode(p.mode);
        if (typeof p.beta === 'number') setBeta(p.beta);
      }),
    [props.id],
  );

  useEffect(() => {
    if (beta <= 0.05) markTask(`${props.id}:ae-holes`);
    if (mode === 'full_ar' && beta >= 0.8) markTask(`${props.id}:posterior-collapse`);
    if (mode === 'vlae' && beta >= 0.8 && beta <= 1.2) markTask(`${props.id}:vlae-rescue`);
  }, [mode, beta, props.id]);

  const reset = () => {
    setMode(initMode);
    setBeta(initBeta);
    setSeed(2013);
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
      aspect={1.36}
      onReset={reset}
      tasks={taskDefs}
      live={`mode=${mode}, beta=${beta.toFixed(1)}, KL=${state.avgKL.toFixed(2)}, recon=${state.reconNll.toFixed(2)}, ELBO=${state.elbo.toFixed(2)}`}
      readout={
        <div class="sim-stats">
          <div class="stat">
            <span>{t.readout.kl}</span>
            <strong class="q" data-testid="vae-kl">
              {state.avgKL.toFixed(2)} nats
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.recon}</span>
            <strong class="q" data-testid="vae-recon">
              {state.reconNll.toFixed(2)} nats
            </strong>
          </div>
          <div class="stat">
            <span>{t.readout.elbo}</span>
            <strong class="q" data-testid="vae-elbo">
              {state.elbo.toFixed(2)} nats
            </strong>
          </div>
        </div>
      }
      controls={
        <>
          <div class="sim-row">
            {(['vanilla', 'vlae', 'full_ar'] as VaeDecoderMode[]).map((m) => (
              <Toggle key={m} label={t.modes[m]} on={mode === m} onChange={() => setMode(m)} />
            ))}
            <Toggle
              label={t.resample}
              on={false}
              onChange={() => setSeed((s) => s + 17)}
            />
          </div>
          <Slider
            label={t.sliders.beta}
            min={0}
            max={3}
            step={0.1}
            value={beta}
            format={(v) => v.toFixed(1)}
            onChange={setBeta}
          />
        </>
      }
    />
  );
}
