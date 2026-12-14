import React, { useMemo, useState } from 'react';
import { CalibrationId, DatasetRow, ModelExperimentResult } from '../ml/types';

interface DistributionComparisonProps {
  modelResult: ModelExperimentResult;
  testRows: DatasetRow[];
  positiveLabel: string;
  negativeLabel: string;
}

type TableFilter = 'largest_shift' | 'overconfident_errors' | 'positives' | 'all';

export const DistributionComparison: React.FC<DistributionComparisonProps> = ({
  modelResult,
  testRows,
  positiveLabel,
  negativeLabel,
}) => {
  const [tableFilter, setTableFilter] = useState<TableFilter>('largest_shift');
  const [compareMethod, setCompareMethod] = useState<Exclude<CalibrationId, 'uncalibrated'>>('platt');

  const rawVariant = modelResult.variants.uncalibrated;
  const plattVariant = modelResult.variants.platt;
  const isoVariant = modelResult.variants.isotonic;
  const activeCalVariant = modelResult.variants[compareMethod];

  // Calibration Mapping Function Geometry
  const mapW = 540;
  const mapH = 340;
  const pad = { top: 20, right: 24, bottom: 40, left: 50 };
  const plotW = mapW - pad.left - pad.right;
  const plotH = mapH - pad.top - pad.bottom;
  const mx = (v: number) => pad.left + v * plotW;
  const my = (v: number) => pad.top + (1 - v) * plotH;

  // Histogram Geometry (Side-by-Side Uncalibrated vs Calibrated split by class)
  const histW = 540;
  const histH = 340;
  const hPad = { top: 20, right: 20, bottom: 40, left: 48 };
  const hPlotW = histW - hPad.left - hPad.right;
  const hPlotH = histH - hPad.top - hPad.bottom;

  const maxBarCount = useMemo(() => {
    let m = 1;
    for (const b of rawVariant.histogram) if (b.count > m) m = b.count;
    for (const b of activeCalVariant.histogram) if (b.count > m) m = b.count;
    return m;
  }, [rawVariant.histogram, activeCalVariant.histogram]);

  // Instance-level comparison rows
  const instanceRows = useMemo(() => {
    const combined = testRows.map((row, idx) => {
      const raw = rawVariant.testProbs[idx];
      const platt = plattVariant.testProbs[idx];
      const iso = isoVariant.testProbs[idx];
      const activeCal = activeCalVariant.testProbs[idx];
      const shift = activeCal - raw;
      return {
        id: row.id,
        label: row.label,
        raw,
        platt,
        iso,
        activeCal,
        shift,
        absShift: Math.abs(shift),
        // Cases where uncalibrated was high/low confident and wrong, or shifted strongly
        misconfidenceScore: row.label === 0 ? raw - activeCal : activeCal - raw,
      };
    });

    if (tableFilter === 'largest_shift') {
      return combined.sort((a, b) => b.absShift - a.absShift).slice(0, 14);
    }
    if (tableFilter === 'overconfident_errors') {
      return combined
        .filter((r) => (r.label === 0 && r.raw >= 0.55) || (r.label === 1 && r.raw <= 0.45))
        .sort((a, b) => b.absShift - a.absShift)
        .slice(0, 14);
    }
    if (tableFilter === 'positives') {
      return combined.filter((r) => r.label === 1).slice(0, 14);
    }
    return combined.slice(0, 14);
  }, [testRows, rawVariant.testProbs, plattVariant.testProbs, isoVariant.testProbs, activeCalVariant.testProbs, tableFilter]);

  return (
    <div className="space-y-6">
      {/* Top Row: Calibration Mapping Curve + Probability Distribution Shift */}
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 pb-4 border-b border-slate-200">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">
              Uncalibrated vs. Calibrated Probability Transformations
            </h2>
            <p className="text-sm text-slate-600 mt-0.5">
              How calibration remaps raw {modelResult.modelName} scores and reshapes the predicted probability distribution.
            </p>
          </div>

          <div className="flex items-center gap-1 bg-slate-100 p-1 rounded-md self-start">
            <button
              type="button"
              onClick={() => setCompareMethod('platt')}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                compareMethod === 'platt'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Platt Scaling
            </button>
            <button
              type="button"
              onClick={() => setCompareMethod('isotonic')}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                compareMethod === 'isotonic'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Isotonic Regression
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 pt-5">
          {/* Chart A: Mapping Curve */}
          <div>
            <div className="flex items-center justify-between mb-2">
              <h3 className="text-sm font-semibold text-slate-900">
                1. Calibration Mapping Function (Raw → Calibrated)
              </h3>
              <span className="text-xs font-mono text-slate-500">
                Blue = Platt · Green = Isotonic
              </span>
            </div>
            <svg
              viewBox={`0 0 ${mapW} ${mapH}`}
              className="w-full h-auto border border-slate-200 rounded bg-slate-50/40"
              role="img"
              aria-label="Calibration mapping curves from raw probability to calibrated probability"
            >
              {[0, 0.2, 0.4, 0.6, 0.8, 1].map((t) => (
                <g key={t}>
                  <line x1={mx(t)} y1={pad.top} x2={mx(t)} y2={mapH - pad.bottom} stroke="#E2E8F0" />
                  <line x1={pad.left} y1={my(t)} x2={mapW - pad.right} y2={my(t)} stroke="#E2E8F0" />
                  <text x={mx(t)} y={mapH - pad.bottom + 16} textAnchor="middle" className="fill-slate-500 text-[10px] font-mono">
                    {t.toFixed(1)}
                  </text>
                  <text x={pad.left - 8} y={my(t) + 3} textAnchor="end" className="fill-slate-500 text-[10px] font-mono">
                    {t.toFixed(1)}
                  </text>
                </g>
              ))}

              <text x={pad.left + plotW / 2} y={mapH - 6} textAnchor="middle" className="fill-slate-700 text-[11px] font-medium">
                Raw Uncalibrated Score (p_raw)
              </text>
              <text
                x={14}
                y={pad.top + plotH / 2}
                textAnchor="middle"
                transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
                className="fill-slate-700 text-[11px] font-medium"
              >
                Calibrated Probability (p_cal)
              </text>

              {/* Identity line */}
              <line
                x1={mx(0)}
                y1={my(0)}
                x2={mx(1)}
                y2={my(1)}
                stroke="#94A3B8"
                strokeWidth={1.5}
                strokeDasharray="5 4"
              />

              {/* Platt Curve */}
              <path
                d={plattVariant.mappingCurve
                  .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${mx(pt.raw)} ${my(pt.calibrated)}`)
                  .join(' ')}
                fill="none"
                stroke="#2563EB"
                strokeWidth={compareMethod === 'platt' ? 2.6 : 1.6}
                opacity={compareMethod === 'platt' ? 1 : 0.45}
              />

              {/* Isotonic Curve */}
              <path
                d={isoVariant.mappingCurve
                  .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${mx(pt.raw)} ${my(pt.calibrated)}`)
                  .join(' ')}
                fill="none"
                stroke="#059669"
                strokeWidth={compareMethod === 'isotonic' ? 2.6 : 1.6}
                opacity={compareMethod === 'isotonic' ? 1 : 0.45}
              />
            </svg>
            <p className="text-xs text-slate-600 mt-2 leading-relaxed">
              Where the curve lies <strong>above</strong> the dashed diagonal, raw scores under-estimated true risk and are adjusted upward; where it lies <strong>below</strong>, raw scores were over-confident and are pulled downward.
            </p>
          </div>

          {/* Chart B: Histogram Comparison (Raw vs Calibrated) */}
          <div>
            <div className="flex items-center justify-between mb-2">
              <h3 className="text-sm font-semibold text-slate-900">
                2. Distribution Shift: Uncalibrated vs. {activeCalVariant.label}
              </h3>
              <span className="text-xs font-mono text-slate-500">
                Red = Raw · {compareMethod === 'platt' ? 'Blue' : 'Green'} = Calibrated
              </span>
            </div>
            <svg
              viewBox={`0 0 ${histW} ${histH}`}
              className="w-full h-auto border border-slate-200 rounded bg-slate-50/40"
              role="img"
              aria-label="Grouped histogram comparing uncalibrated and calibrated probability distributions"
            >
              {[0, 0.25, 0.5, 0.75, 1].map((t) => (
                <g key={t}>
                  <line
                    x1={hPad.left}
                    y1={hPad.top + (1 - t) * hPlotH}
                    x2={histW - hPad.right}
                    y2={hPad.top + (1 - t) * hPlotH}
                    stroke="#E2E8F0"
                  />
                  <text
                    x={hPad.left - 8}
                    y={hPad.top + (1 - t) * hPlotH + 3}
                    textAnchor="end"
                    className="fill-slate-500 text-[10px] font-mono tabular-nums"
                  >
                    {Math.round(t * maxBarCount)}
                  </text>
                </g>
              ))}

              {[0, 0.2, 0.4, 0.6, 0.8, 1].map((t) => (
                <text
                  key={`x-${t}`}
                  x={hPad.left + t * hPlotW}
                  y={histH - hPad.bottom + 16}
                  textAnchor="middle"
                  className="fill-slate-500 text-[10px] font-mono tabular-nums"
                >
                  {t.toFixed(1)}
                </text>
              ))}

              <text x={hPad.left + hPlotW / 2} y={histH - 6} textAnchor="middle" className="fill-slate-700 text-[11px] font-medium">
                Predicted Probability Bin (20 intervals)
              </text>
              <text
                x={14}
                y={hPad.top + hPlotH / 2}
                textAnchor="middle"
                transform={`rotate(-90 14 ${hPad.top + hPlotH / 2})`}
                className="fill-slate-700 text-[11px] font-medium"
              >
                Test Instances
              </text>

              {rawVariant.histogram.map((rb, idx) => {
                const cb = activeCalVariant.histogram[idx];
                const slotW = hPlotW / rawVariant.histogram.length;
                const barW = Math.max(3, slotW * 0.4);
                const x0 = hPad.left + idx * slotW + slotW * 0.08;
                const x1 = x0 + barW + 1;

                const rawH = (rb.count / maxBarCount) * hPlotH;
                const calH = (cb.count / maxBarCount) * hPlotH;
                const baseY = hPad.top + hPlotH;

                return (
                  <g key={idx}>
                    <rect
                      x={x0}
                      y={baseY - rawH}
                      width={barW}
                      height={rawH}
                      fill="#DC2626"
                      fillOpacity={0.68}
                    />
                    <rect
                      x={x1}
                      y={baseY - calH}
                      width={barW}
                      height={calH}
                      fill={compareMethod === 'platt' ? '#2563EB' : '#059669'}
                      fillOpacity={0.82}
                    />
                  </g>
                );
              })}
            </svg>
            <p className="text-xs text-slate-600 mt-2 leading-relaxed">
              Notice how tree ensembles compress scores toward the center while Naive Bayes piles predictions near 0 and 1; calibration redistributes density to match empirical class odds.
            </p>
          </div>
        </div>
      </div>

      {/* Bottom Row: Instance-Level Probability Audit Table */}
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 pb-4 border-b border-slate-200">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              Instance-Level Score Audit (Test Set)
            </h3>
            <p className="text-xs text-slate-600 mt-0.5">
              Individual held-out predictions showing raw scores alongside Platt Scaling and Isotonic Regression outputs.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1 bg-slate-100 p-1 rounded-md">
            {(
              [
                ['largest_shift', 'Largest Shifts'],
                ['overconfident_errors', 'Boundary Disagreements'],
                ['positives', 'True Positives'],
                ['all', 'First 14'],
              ] as [TableFilter, string][]
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setTableFilter(key)}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  tableFilter === key
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto mt-3">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-xs text-slate-500">
                <th className="py-2.5 pr-4 font-medium">Case ID</th>
                <th className="py-2.5 px-3 font-medium">Observed Outcome</th>
                <th className="py-2.5 px-3 font-medium text-right">Uncalibrated</th>
                <th className="py-2.5 px-3 font-medium text-right">Platt Scaling</th>
                <th className="py-2.5 px-3 font-medium text-right">Isotonic</th>
                <th className="py-2.5 pl-3 font-medium text-right">
                  Δ ({activeCalVariant.label})
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-sm">
              {instanceRows.length === 0 ? (
                <tr>
                  <td colSpan={6} className="py-6 text-center text-xs text-slate-500">
                    No test instances match this filter on the current split.
                  </td>
                </tr>
              ) : (
                instanceRows.map((r) => (
                  <tr key={r.id} className="hover:bg-slate-50/70">
                    <td className="py-2.5 pr-4 font-mono tabular-nums text-xs text-slate-700">
                      #{String(r.id).padStart(4, '0')}
                    </td>
                    <td className="py-2.5 px-3 text-xs font-medium">
                      <span className={r.label === 1 ? 'text-slate-900' : 'text-slate-500'}>
                        {r.label === 1 ? `▲ ${positiveLabel}` : `○ ${negativeLabel}`}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-xs text-rose-700">
                      {(r.raw * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-xs text-blue-700 font-medium">
                      {(r.platt * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-xs text-emerald-700 font-medium">
                      {(r.iso * 100).toFixed(1)}%
                    </td>
                    <td
                      className={`py-2.5 pl-3 text-right font-mono tabular-nums text-xs font-medium ${
                        r.shift >= 0 ? 'text-blue-700' : 'text-amber-700'
                      }`}
                    >
                      {r.shift >= 0 ? '+' : ''}
                      {(r.shift * 100).toFixed(1)} pp
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
