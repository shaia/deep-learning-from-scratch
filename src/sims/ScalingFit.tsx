import { useEffect, useState } from 'preact/hooks';
import data from '../../topics/14-scaling-laws/anim/assets.json';
import { forecast } from '~/dl/scaling';
import { subscribeSteps } from '~/ui/steps';
import type { Lang } from '~/i18n';
import { Slider, Toggle } from './core/SimShell';

const best = data.budgets.map((_, i) => Math.min(...data.losses.map(row => row[i])));
const last = best.length - 1;

export default function ScalingFit({ id, lang }: { id: string; lang: Lang }) {
  const he = lang === 'he';
  const [count, setCount] = useState(5);
  const [floor, setFloor] = useState(data.floor);
  const [residuals, setResiduals] = useState(false);
  useEffect(() => subscribeSteps(id, p => {
    if (typeof p.count === 'number') setCount(p.count);
    setFloor(typeof p.floor === 'number' ? p.floor : data.floor);
    setResiduals(p.residuals === true);
  }), [id]);

  const fit = forecast(data.budgets, best, floor, count);
  const observed = residuals ? fit.errors : best.map(v => Math.log(v - floor));
  const line = residuals ? best.map(() => 0) : fit.predicted.map(v => Math.log(v - floor));
  const min = Math.min(...observed, ...line);
  const max = Math.max(...observed, ...line);
  const x = (i: number) => 62 + 53 * i;
  const y = (v: number) => 201 - 155 * (v - min) / (max - min);
  const title = residuals
    ? (he ? 'הפסד נמדד פחות תחזית' : 'Measured loss minus prediction')
    : (he ? 'לוגריתם ההפסד העודף' : 'Log excess loss · ln(L − E)');
  return (
    <div class="sim">
      <svg viewBox="0 0 410 250" width="100%" dir="ltr" role="img" aria-label={title}>
        <g fill="currentColor" fontSize="13">
          <text x="205" y="20" textAnchor="middle" fontWeight="bold">{title}</text>
          {[min, residuals ? 0 : (max + min)/2, max].map(v => <g>
            <line x1="53" x2="392" y1={y(v)} y2={y(v)} stroke="currentColor" opacity=".18" />
            <text x="48" y={y(v)+4} textAnchor="end">{v.toFixed(2)}</text>
          </g>)}
          {count <= last && <rect x={x(count)-26} y="32" width={411-x(count)} height="183"
            fill="currentColor" opacity=".07" />}
          {line.map((v, i) => i > 0 && <line x1={x(i-1)} y1={y(line[i-1])} x2={x(i)} y2={y(v)}
            stroke="currentColor" strokeWidth="2" strokeDasharray={i >= count ? '5 4' : undefined} />)}
          {observed.map((v, i) => <g>
            <line x1={x(i)} x2={x(i)} y1={y(line[i])} y2={y(v)} stroke="currentColor" opacity=".45" />
            <circle cx={x(i)} cy={y(v)} r="5" fill={i < count ? 'currentColor' : 'none'}
              stroke="currentColor" strokeWidth="2" />
            <text x={x(i)} y="236" textAnchor="middle">{2**i}×</text>
          </g>)}
        </g>
      </svg>
      <div class="sim-readout" aria-live="polite">
        <div class="sim-stats">
          <div class="stat"><span>γ</span><strong dir="ltr" data-testid="fit-gamma">{fit.alpha.toFixed(3)}</strong></div>
          <div class="stat"><span>R²</span><strong>{fit.r2.toFixed(3)}</strong></div>
          <div class="stat"><span>{he ? 'תחזית ב־64×' : '64× prediction'}</span><strong>{fit.predicted[last].toFixed(4)}</strong></div>
          <div class="stat"><span>{he ? 'שארית ב־64×' : '64× residual'}</span>
            <strong dir="ltr" data-testid="fit-error">{fit.errors[last].toFixed(4)}</strong></div>
        </div>
      </div>
      <div class="sim-controls">
        <Slider label={he ? 'נקודות להתאמה' : 'Points in fit'} min={3} max={7} step={1}
          value={count} format={String} onChange={setCount} />
        <Slider label={he ? 'רצפה משוערת' : 'Assumed floor'} min={0} max={1.45} step={.001}
          value={floor} format={v => v.toFixed(4)} onChange={setFloor} />
        <div class="sim-row">
          <Toggle label={he ? 'שאריות' : 'Residuals'} on={residuals} onChange={setResiduals} />
          <Toggle label={he ? 'רצפה ידועה' : 'Known floor'} on={floor === data.floor}
            onChange={() => setFloor(data.floor)} />
        </div>
      </div>
    </div>
  );
}
