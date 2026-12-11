export interface LineSeries {
  label: string;
  color: string;
  points: number[];
}

interface MultiLineChartProps {
  series: LineSeries[];
  yMax: number;
  yFormat?: (v: number) => string;
  height?: number;
  testId?: string;
}

/** Pure-SVG multi-line chart (no chart library). Responsive via viewBox. */
export function MultiLineChart({ series, yMax, yFormat, height = 240, testId }: MultiLineChartProps) {
  const W = 720;
  const H = height;
  const padL = 52;
  const padR = 14;
  const padT = 12;
  const padB = 28;
  const innerW = W - padL - padR;
  const innerH = H - padT - padB;
  const stepCount = Math.max(1, ...series.map((s) => s.points.length - 1));
  const fmtY = yFormat ?? ((v: number) => String(Math.round(v)));

  const x = (idx: number) => padL + (innerW * idx) / stepCount;
  const y = (v: number) => padT + innerH - (innerH * Math.min(1, Math.max(0, v / yMax)));

  const gridVals = [0, 0.25, 0.5, 0.75, 1].map((f) => f * yMax);

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label="cumulative chart"
      data-testid={testId}
      style={{ width: '100%', height: 'auto' }}
    >
      {gridVals.map((v) => (
        <g key={v}>
          <line x1={padL} x2={W - padR} y1={y(v)} y2={y(v)} stroke="#1c2939" strokeWidth="1" />
          <text x={padL - 8} y={y(v) + 4} textAnchor="end" fill="#5f7690" fontSize="11" fontFamily="monospace">
            {fmtY(v)}
          </text>
        </g>
      ))}
      {Array.from({ length: stepCount + 1 }, (_, idx) => (
        <text
          key={idx}
          x={x(idx)}
          y={H - 8}
          textAnchor="middle"
          fill="#5f7690"
          fontSize="11"
          fontFamily="monospace"
        >
          {idx}
        </text>
      ))}
      {series.map((s) => {
        const pts = s.points.map((v, idx) => `${x(idx)},${y(v)}`).join(' ');
        return (
          <g key={s.label}>
            <polyline
              points={pts}
              fill="none"
              stroke={s.color}
              strokeWidth="2.5"
              strokeLinejoin="round"
              strokeLinecap="round"
            />
            {s.points.map((v, idx) => (
              <circle key={idx} cx={x(idx)} cy={y(v)} r="3.2" fill={s.color} stroke="#0b0f14" strokeWidth="1" />
            ))}
          </g>
        );
      })}
    </svg>
  );
}

interface BarRow {
  label: string;
  value: number;
  color: string;
  display: string;
}

/** Pure-SVG horizontal bars with value labels. */
export function HorizontalBars({ rows, testId }: { rows: BarRow[]; testId?: string }) {
  const W = 720;
  const rowH = 34;
  const H = rows.length * rowH + 8;
  const labelW = 190;
  const max = Math.max(1e-9, ...rows.map((r) => r.value));
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="comparison bars" data-testid={testId} style={{ width: '100%', height: 'auto' }}>
      {rows.map((r, idx) => {
        const y0 = idx * rowH + 4;
        const barW = ((W - labelW - 190) * r.value) / max;
        return (
          <g key={r.label}>
            <text x={labelW - 10} y={y0 + 17} textAnchor="end" fill="#93a9bf" fontSize="12.5" fontFamily="monospace">
              {r.label}
            </text>
            <rect x={labelW} y={y0} width={Math.max(2, barW)} height="18" rx="5" fill={r.color} />
            <text x={labelW + barW + 10} y={y0 + 14} fill="#e6edf3" fontSize="12.5" fontFamily="monospace" fontWeight="700">
              {r.display}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
