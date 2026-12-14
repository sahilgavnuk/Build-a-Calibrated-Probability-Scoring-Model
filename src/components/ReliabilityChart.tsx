import React, { useMemo, useState } from 'react';
import { CalibrationId, ModelExperimentResult, ModelId, ReliabilityBin } from '../ml/types';

interface ReliabilityChartProps {
  modelResult: ModelExperimentResult;
  allModels: Record<ModelId, ModelExperimentResult>;
  onSelectModel: (id: ModelId) => void;
}

const VARIANT_META: Record<
  CalibrationId,
  { label: string; color: string; strokeDash?: string; marker: 'square' | 'circle' | 'diamond' }
> = {
  uncalibrated: {
    label: 'Uncalibrated',
    color: '#DC2626',
    strokeDash: '6 4',
    marker: 'square',
  },
  platt: {
    label: 'Platt Scaling',
    color: '#2563EB',
    marker: 'circle',
  },
  isotonic: {
    label: 'Isotonic Regression',
    color: '#059669',
    marker: 'diamond',
  },
};

export const ReliabilityChart: React.FC<ReliabilityChartProps> = ({
  modelResult,
  allModels,
  onSelectModel,
}) => {
  const [visible, setVisible] = useState<Record<CalibrationId, boolean>>({
    uncalibrated: true,
    platt: true,
    isotonic: true,
  });
  const [showCI, setShowCI] = useState(true);
  const [showGapBars, setShowGapBars] = useState(true);
  const [focusVariant, setFocusVariant] = useState<CalibrationId>('platt');
  const [hoveredBinIdx, setHoveredBinIdx] = useState<number | null>(null);

  const toggleVariant = (id: CalibrationId) => {
    setVisible((prev) => {
      const next = { ...prev, [id]: !prev[id] };
      if (!next.uncalibrated && !next.platt && !next.isotonic) {
        return prev; // keep at least one active
      }
      return next;
    });
  };

  // SVG Coordinate geometry (Main Reliability Diagram)
  const W = 680;
  const H = 420;
  const pad = { top: 24, right: 28, bottom: 42, left: 56 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const xScale = (v: number) => pad.left + Math.max(0, Math.min(1, v)) * plotW;
  const yScale = (v: number) => pad.top + (1 - Math.max(0, Math.min(1, v))) * plotH;

  // Histogram SVG geometry
  const HH = 140;
  const hPad = { top: 16, right: 28, bottom: 32, left: 56 };
  const hPlotW = W - hPad.left - hPad.right;
  const hPlotH = HH - hPad.top - hPad.bottom;

  const activeBins = modelResult.variants[focusVariant].bins;
  const nonEmptyBins = activeBins.filter((b) => b.count > 0);
  const defaultBin = nonEmptyBins[Math.floor(nonEmptyBins.length / 2)] ?? activeBins[0];
  const inspectedBinIndex = hoveredBinIdx ?? defaultBin?.binIndex ?? 0;

  const maxHistCount = useMemo(() => {
    let maxC = 1;
    (['uncalibrated', 'platt', 'isotonic'] as CalibrationId[]).forEach((vid) => {
      if (!visible[vid]) return;
      for (const hb of modelResult.variants[vid].histogram) {
        if (hb.count > maxC) maxC = hb.count;
      }
    });
    return maxC;
  }, [modelResult, visible]);

  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

  const renderMarker = (
    cx: number,
    cy: number,
    marker: 'square' | 'circle' | 'diamond',
    color: string,
    isHighlighted: boolean
  ) => {
    const r = isHighlighted ? 5.5 : 4;
    if (marker === 'circle') {
      return (
        <circle
          cx={cx}
          cy={cy}
          r={r}
          fill="#FFFFFF"
          stroke={color}
          strokeWidth={isHighlighted ? 2.5 : 2}
        />
      );
    }
    if (marker === 'square') {
      return (
        <rect
          x={cx - r}
          y={cy - r}
          width={r * 2}
          height={r * 2}
          fill="#FFFFFF"
          stroke={color}
          strokeWidth={isHighlighted ? 2.5 : 2}
        />
      );
    }
    return (
      <polygon
        points={`${cx},${cy - r - 1} ${cx + r + 1},${cy} ${cx},${cy + r + 1} ${cx - r - 1},${cy}`}
        fill="#FFFFFF"
        stroke={color}
        strokeWidth={isHighlighted ? 2.5 : 2}
      />
    );
  };

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const svg = e.currentTarget;
    const rect = svg.getBoundingClientRect();
    const scaleX = W / rect.width;
    const mouseX = (e.clientX - rect.left) * scaleX;
    const normX = (mouseX - pad.left) / plotW;
    if (normX < 0 || normX > 1) {
      setHoveredBinIdx(null);
      return;
    }

    // Find closest non-empty bin in focusVariant by meanPredicted
    const bins = modelResult.variants[focusVariant].bins;
    let bestIdx: number | null = null;
    let bestDist = Infinity;
    for (const b of bins) {
      if (b.count === 0) continue;
      const d = Math.abs(b.meanPredicted - normX);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = b.binIndex;
      }
    }
    setHoveredBinIdx(bestIdx);
  };

  const renderBinRow = (vid: CalibrationId) => {
    const bin: ReliabilityBin | undefined = modelResult.variants[vid].bins[inspectedBinIndex];
    const meta = VARIANT_META[vid];
    if (!bin) return null;
    return (
      <tr key={vid} className="border-t border-slate-100">
        <td className="py-2 pr-3 text-xs font-medium text-slate-800 whitespace-nowrap">
          <span
            className="inline-block w-2.5 h-2.5 mr-2 align-middle"
            style={{ backgroundColor: meta.color }}
          />
          {meta.label}
        </td>
        <td className="py-2 px-2 text-right font-mono tabular-nums text-xs text-slate-600">
          {bin.count}
        </td>
        <td className="py-2 px-2 text-right font-mono tabular-nums text-xs text-slate-900">
          {bin.count > 0 ? `${(bin.meanPredicted * 100).toFixed(1)}%` : '—'}
        </td>
        <td className="py-2 px-2 text-right font-mono tabular-nums text-xs text-slate-900">
          {bin.count > 0 ? `${(bin.empiricalFraction * 100).toFixed(1)}%` : '—'}
        </td>
        <td
          className={`py-2 pl-2 text-right font-mono tabular-nums text-xs font-medium ${
            bin.gap > 0.08 ? 'text-rose-600' : bin.gap > 0.03 ? 'text-amber-600' : 'text-emerald-600'
          }`}
        >
          {bin.count > 0 ? `${(bin.gap * 100).toFixed(1)} pp` : '—'}
        </td>
      </tr>
    );
  };

  return (
    <div className="space-y-6">
      {/* Main Reliability & Histogram Container */}
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">
              Reliability Diagram &amp; Confidence Distribution
            </h2>
            <p className="text-sm text-slate-600 mt-0.5">
              Comparing predicted probability against observed positive frequency on held-out test cases ({modelResult.modelName}).
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {(['uncalibrated', 'platt', 'isotonic'] as CalibrationId[]).map((vid) => {
              const meta = VARIANT_META[vid];
              const isOn = visible[vid];
              return (
                <button
                  key={vid}
                  type="button"
                  onClick={() => toggleVariant(vid)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 flex items-center gap-2 ${
                    isOn
                      ? 'bg-slate-50 border-slate-300 text-slate-900'
                      : 'bg-white border-slate-200 text-slate-400 hover:text-slate-600'
                  }`}
                >
                  <span
                    className="inline-block w-3 h-0.5"
                    style={{
                      backgroundColor: isOn ? meta.color : '#CBD5E1',
                      borderTop: meta.strokeDash ? `2px dashed ${isOn ? meta.color : '#CBD5E1'}` : undefined,
                    }}
                  />
                  {meta.label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Chart + Bin Inspector Split */}
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 pt-5 items-start">
          <div className="xl:col-span-8">
            {/* Toolbar above SVG */}
            <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
              <div className="flex items-center gap-1 bg-slate-100 p-1 rounded-md">
                <span className="text-xs text-slate-500 px-2">Gap focus:</span>
                {(['uncalibrated', 'platt', 'isotonic'] as CalibrationId[]).map((vid) => (
                  <button
                    key={vid}
                    type="button"
                    onClick={() => setFocusVariant(vid)}
                    className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                      focusVariant === vid
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {VARIANT_META[vid].label}
                  </button>
                ))}
              </div>

              <div className="flex items-center gap-4 text-xs text-slate-600">
                <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={showGapBars}
                    onChange={(e) => setShowGapBars(e.target.checked)}
                    className="accent-blue-600 rounded"
                  />
                  Show calibration gap
                </label>
                <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={showCI}
                    onChange={(e) => setShowCI(e.target.checked)}
                    className="accent-blue-600 rounded"
                  />
                  95% Wilson CI
                </label>
              </div>
            </div>

            {/* Reliability Diagram SVG */}
            <svg
              viewBox={`0 0 ${W} ${H}`}
              className="w-full h-auto border border-slate-200 rounded bg-slate-50/40 cursor-crosshair select-none"
              onMouseMove={handleMouseMove}
              onMouseLeave={() => setHoveredBinIdx(null)}
              role="img"
              aria-label="Reliability diagram showing predicted probability versus observed positive fraction"
            >
              {/* Gridlines */}
              {ticks.map((t) => (
                <g key={t}>
                  <line
                    x1={xScale(t)}
                    y1={pad.top}
                    x2={xScale(t)}
                    y2={H - pad.bottom}
                    stroke="#E2E8F0"
                    strokeWidth={1}
                  />
                  <line
                    x1={pad.left}
                    y1={yScale(t)}
                    x2={W - pad.right}
                    y2={yScale(t)}
                    stroke="#E2E8F0"
                    strokeWidth={1}
                  />
                  <text
                    x={xScale(t)}
                    y={H - pad.bottom + 18}
                    textAnchor="middle"
                    className="fill-slate-500 text-[11px] font-mono tabular-nums"
                  >
                    {t.toFixed(1)}
                  </text>
                  <text
                    x={pad.left - 10}
                    y={yScale(t) + 4}
                    textAnchor="end"
                    className="fill-slate-500 text-[11px] font-mono tabular-nums"
                  >
                    {t.toFixed(1)}
                  </text>
                </g>
              ))}

              {/* Axis Titles */}
              <text
                x={pad.left + plotW / 2}
                y={H - 6}
                textAnchor="middle"
                className="fill-slate-700 text-[12px] font-medium"
              >
                Mean Predicted Probability
              </text>
              <text
                x={16}
                y={pad.top + plotH / 2}
                textAnchor="middle"
                transform={`rotate(-90 16 ${pad.top + plotH / 2})`}
                className="fill-slate-700 text-[12px] font-medium"
              >
                Fraction of Positives (Empirical)
              </text>

              {/* Perfect Calibration Diagonal */}
              <line
                x1={xScale(0)}
                y1={yScale(0)}
                x2={xScale(1)}
                y2={yScale(1)}
                stroke="#64748B"
                strokeWidth={1.5}
                strokeDasharray="5 5"
              />
              <text
                x={xScale(0.76)}
                y={yScale(0.81)}
                transform={`rotate(-31 ${xScale(0.76)} ${yScale(0.81)})`}
                className="fill-slate-500 text-[10px] font-mono"
              >
                Perfect Calibration (y = x)
              </text>

              {/* Calibration Gap Bars for focused variant */}
              {showGapBars &&
                modelResult.variants[focusVariant].bins.map((b) => {
                  if (b.count === 0) return null;
                  const cx = xScale(b.meanPredicted);
                  const yEmp = yScale(b.empiricalFraction);
                  const yDiag = yScale(b.meanPredicted);
                  const isActive = b.binIndex === inspectedBinIndex;
                  return (
                    <line
                      key={`gap-${b.binIndex}`}
                      x1={cx}
                      y1={yEmp}
                      x2={cx}
                      y2={yDiag}
                      stroke={VARIANT_META[focusVariant].color}
                      strokeOpacity={isActive ? 0.65 : 0.25}
                      strokeWidth={isActive ? 7 : 4}
                    />
                  );
                })}

              {/* 95% Wilson CI Whiskers for focused variant */}
              {showCI &&
                modelResult.variants[focusVariant].bins.map((b) => {
                  if (b.count < 2) return null;
                  const cx = xScale(b.meanPredicted);
                  const yLo = yScale(b.ciLow);
                  const yHi = yScale(b.ciHigh);
                  return (
                    <g key={`ci-${b.binIndex}`} opacity={0.45}>
                      <line
                        x1={cx}
                        y1={yLo}
                        x2={cx}
                        y2={yHi}
                        stroke={VARIANT_META[focusVariant].color}
                        strokeWidth={1.25}
                      />
                      <line
                        x1={cx - 3}
                        y1={yLo}
                        x2={cx + 3}
                        y2={yLo}
                        stroke={VARIANT_META[focusVariant].color}
                        strokeWidth={1.25}
                      />
                      <line
                        x1={cx - 3}
                        y1={yHi}
                        x2={cx + 3}
                        y2={yHi}
                        stroke={VARIANT_META[focusVariant].color}
                        strokeWidth={1.25}
                      />
                    </g>
                  );
                })}

              {/* Calibration Curves & Markers */}
              {(['uncalibrated', 'platt', 'isotonic'] as CalibrationId[]).map((vid) => {
                if (!visible[vid]) return null;
                const meta = VARIANT_META[vid];
                const pts = modelResult.variants[vid].bins.filter((b) => b.count > 0);
                if (pts.length === 0) return null;
                const pathD = pts
                  .map((b, i) => `${i === 0 ? 'M' : 'L'} ${xScale(b.meanPredicted)} ${yScale(b.empiricalFraction)}`)
                  .join(' ');

                return (
                  <g key={vid}>
                    <path
                      d={pathD}
                      fill="none"
                      stroke={meta.color}
                      strokeWidth={vid === focusVariant ? 2.5 : 2}
                      strokeDasharray={meta.strokeDash}
                      strokeLinejoin="round"
                    />
                    {pts.map((b) => (
                      <g key={`${vid}-${b.binIndex}`}>
                        {renderMarker(
                          xScale(b.meanPredicted),
                          yScale(b.empiricalFraction),
                          meta.marker,
                          meta.color,
                          b.binIndex === inspectedBinIndex
                        )}
                      </g>
                    ))}
                  </g>
                );
              })}

              {/* Crosshair Guide on Inspected Bin */}
              {defaultBin && (
                <line
                  x1={xScale(
                    modelResult.variants[focusVariant].bins[inspectedBinIndex]?.meanPredicted ?? 0.5
                  )}
                  y1={pad.top}
                  x2={xScale(
                    modelResult.variants[focusVariant].bins[inspectedBinIndex]?.meanPredicted ?? 0.5
                  )}
                  y2={H - pad.bottom}
                  stroke="#0F172A"
                  strokeOpacity={0.18}
                  strokeDasharray="2 2"
                />
              )}
            </svg>

            {/* Paired Predicted Probability Histogram */}
            <div className="mt-3">
              <div className="flex items-center justify-between text-xs text-slate-500 mb-1 px-1">
                <span>Test Set Predicted Probability Density (20 bins)</span>
                <span className="font-mono tabular-nums">Max bin count: {maxHistCount}</span>
              </div>
              <svg
                viewBox={`0 0 ${W} ${HH}`}
                className="w-full h-auto border border-slate-200 rounded bg-white"
                role="img"
                aria-label="Histogram of predicted probability counts across 20 bins"
              >
                {ticks.map((t) => (
                  <g key={`ht-${t}`}>
                    <line
                      x1={hPad.left + t * hPlotW}
                      y1={hPad.top}
                      x2={hPad.left + t * hPlotW}
                      y2={HH - hPad.bottom}
                      stroke="#F1F5F9"
                      strokeWidth={1}
                    />
                    <text
                      x={hPad.left + t * hPlotW}
                      y={HH - 10}
                      textAnchor="middle"
                      className="fill-slate-500 text-[10px] font-mono tabular-nums"
                    >
                      {t.toFixed(1)}
                    </text>
                  </g>
                ))}

                {(['uncalibrated', 'platt', 'isotonic'] as CalibrationId[]).map((vid) => {
                  if (!visible[vid]) return null;
                  const meta = VARIANT_META[vid];
                  const hist = modelResult.variants[vid].histogram;
                  const polyPts = hist
                    .map((hb) => {
                      const cx = hPad.left + ((hb.lower + hb.upper) / 2) * hPlotW;
                      const cy = hPad.top + (1 - hb.count / maxHistCount) * hPlotH;
                      return `${cx},${cy}`;
                    })
                    .join(' ');
                  return (
                    <polyline
                      key={`hist-${vid}`}
                      points={polyPts}
                      fill="none"
                      stroke={meta.color}
                      strokeWidth={1.8}
                      strokeDasharray={meta.strokeDash}
                      opacity={0.9}
                    />
                  );
                })}

                <text
                  x={16}
                  y={hPad.top + hPlotH / 2}
                  textAnchor="middle"
                  transform={`rotate(-90 16 ${hPad.top + hPlotH / 2})`}
                  className="fill-slate-500 text-[10px]"
                >
                  Count
                </text>
              </svg>
            </div>
          </div>

          {/* Right Column: Crosshair Bin Inspector & Diagnostics */}
          <div className="xl:col-span-4 space-y-5">
            <div className="border border-slate-200 rounded-lg p-4 bg-slate-50/70">
              <div className="flex items-center justify-between pb-2.5 border-b border-slate-200">
                <h3 className="text-sm font-semibold text-slate-900">
                  Bin {inspectedBinIndex + 1} Probe
                </h3>
                <span className="text-xs font-mono tabular-nums text-slate-600">
                  [{(activeBins[inspectedBinIndex]?.lower ?? 0).toFixed(2)},{' '}
                  {(activeBins[inspectedBinIndex]?.upper ?? 1).toFixed(2)}]
                </span>
              </div>

              <table className="w-full mt-2">
                <thead>
                  <tr className="text-[11px] text-slate-500 text-right">
                    <th className="text-left font-medium py-1 pr-2">Method</th>
                    <th className="font-medium py-1 px-2">n</th>
                    <th className="font-medium py-1 px-2">Pred</th>
                    <th className="font-medium py-1 px-2">Obs</th>
                    <th className="font-medium py-1 pl-2">Gap</th>
                  </tr>
                </thead>
                <tbody>
                  {(['uncalibrated', 'platt', 'isotonic'] as CalibrationId[]).map(renderBinRow)}
                </tbody>
              </table>

              {activeBins[inspectedBinIndex] && activeBins[inspectedBinIndex].count > 0 && (
                <p className="mt-3 pt-2.5 border-t border-slate-200 text-xs text-slate-600 leading-relaxed">
                  {activeBins[inspectedBinIndex].signedGap > 0.025
                    ? `Under-confident in this bin (${VARIANT_META[focusVariant].label}): actual positive frequency exceeds mean predicted score by ${(activeBins[inspectedBinIndex].signedGap * 100).toFixed(1)} percentage points.`
                    : activeBins[inspectedBinIndex].signedGap < -0.025
                      ? `Over-confident in this bin (${VARIANT_META[focusVariant].label}): predicted score exceeds actual frequency by ${(Math.abs(activeBins[inspectedBinIndex].signedGap) * 100).toFixed(1)} percentage points.`
                      : `Well-calibrated in this bin (${VARIANT_META[focusVariant].label}): predicted score tracks empirical frequency within ${(activeBins[inspectedBinIndex].gap * 100).toFixed(1)} percentage points.`}
                </p>
              )}
            </div>

            {/* Calibration Summary Table for Active Model */}
            <div className="border border-slate-200 rounded-lg p-4 bg-white">
              <h3 className="text-sm font-semibold text-slate-900 pb-2.5 border-b border-slate-200">
                Held-Out Test Metrics ({modelResult.modelName})
              </h3>
              <div className="divide-y divide-slate-100 mt-1">
                {(['uncalibrated', 'platt', 'isotonic'] as CalibrationId[]).map((vid) => {
                  const v = modelResult.variants[vid];
                  const m = v.metrics;
                  const meta = VARIANT_META[vid];
                  const eceDelta =
                    vid === 'uncalibrated'
                      ? null
                      : m.ece - modelResult.variants.uncalibrated.metrics.ece;

                  return (
                    <div key={vid} className="py-3">
                      <div className="flex items-center justify-between mb-1.5">
                        <span className="text-xs font-semibold text-slate-900 flex items-center gap-2">
                          <span
                            className="inline-block w-2.5 h-2.5"
                            style={{ backgroundColor: meta.color }}
                          />
                          {meta.label}
                        </span>
                        {eceDelta !== null && (
                          <span
                            className={`text-xs font-mono tabular-nums font-medium ${
                              eceDelta <= 0 ? 'text-emerald-700' : 'text-rose-700'
                            }`}
                          >
                            {eceDelta <= 0 ? '▼' : '▲'} {Math.abs(eceDelta * 100).toFixed(2)} pp ECE
                          </span>
                        )}
                      </div>
                      <div className="grid grid-cols-4 gap-2 text-xs">
                        <div>
                          <div className="text-slate-500 text-[11px]">ECE</div>
                          <div className="font-mono tabular-nums font-semibold text-slate-900">
                            {(m.ece * 100).toFixed(2)}%
                          </div>
                        </div>
                        <div>
                          <div className="text-slate-500 text-[11px]">Brier</div>
                          <div className="font-mono tabular-nums font-semibold text-slate-900">
                            {m.brierScore.toFixed(4)}
                          </div>
                        </div>
                        <div>
                          <div className="text-slate-500 text-[11px]">Log Loss</div>
                          <div className="font-mono tabular-nums font-semibold text-slate-900">
                            {m.logLoss.toFixed(4)}
                          </div>
                        </div>
                        <div>
                          <div className="text-slate-500 text-[11px]">ROC-AUC</div>
                          <div className="font-mono tabular-nums font-semibold text-slate-900">
                            {m.rocAuc.toFixed(3)}
                          </div>
                        </div>
                      </div>
                      <p className="text-[11px] font-mono text-slate-500 mt-1.5 truncate">
                        {v.paramsSummary}
                      </p>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Cross-Model Reliability Comparison Matrix (Small Multiples) */}
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 pb-4 border-b border-slate-200">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              Cross-Model Calibration Comparison
            </h3>
            <p className="text-xs text-slate-600 mt-0.5">
              Side-by-side comparison of uncalibrated versus calibrated curves across all trained classifiers. Click any panel to inspect it above.
            </p>
          </div>
          <span className="text-xs text-slate-500 font-mono">
            Dashed = Uncalibrated · Solid Blue = Platt · Solid Green = Isotonic
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-5 pt-5">
          {(['logistic', 'random_forest', 'naive_bayes'] as ModelId[]).map((mid) => {
            const mr = allModels[mid];
            const isSelected = mr.modelId === modelResult.modelId;
            const rawEce = mr.variants.uncalibrated.metrics.ece;
            const bestCal =
              mr.variants.platt.metrics.ece <= mr.variants.isotonic.metrics.ece
                ? mr.variants.platt
                : mr.variants.isotonic;
            const mw = 260;
            const mh = 200;
            const mp = { top: 14, right: 14, bottom: 26, left: 32 };
            const mpw = mw - mp.left - mp.right;
            const mph = mh - mp.top - mp.bottom;
            const mx = (v: number) => mp.left + v * mpw;
            const my = (v: number) => mp.top + (1 - v) * mph;

            return (
              <button
                key={mid}
                type="button"
                onClick={() => onSelectModel(mid)}
                className={`text-left rounded-lg border p-4 transition-colors ${
                  isSelected
                    ? 'border-blue-600 bg-blue-50/20'
                    : 'border-slate-200 bg-white hover:border-slate-300'
                }`}
              >
                <div className="flex items-center justify-between mb-1">
                  <span className="text-sm font-semibold text-slate-900">{mr.modelName}</span>
                  <span className="text-xs font-mono tabular-nums text-slate-600">
                    AUC {mr.variants.uncalibrated.metrics.rocAuc.toFixed(3)}
                  </span>
                </div>
                <div className="text-xs text-slate-500 mb-3 flex items-center gap-2 font-mono tabular-nums">
                  <span>Raw ECE: {(rawEce * 100).toFixed(2)}%</span>
                  <span aria-hidden="true">·</span>
                  <span className="text-emerald-700 font-medium">
                    Best Cal: {(bestCal.metrics.ece * 100).toFixed(2)}%
                  </span>
                </div>

                <svg viewBox={`0 0 ${mw} ${mh}`} className="w-full h-auto bg-slate-50/60 rounded border border-slate-100">
                  {[0, 0.5, 1].map((t) => (
                    <g key={t}>
                      <line x1={mx(t)} y1={mp.top} x2={mx(t)} y2={mh - mp.bottom} stroke="#E2E8F0" />
                      <line x1={mp.left} y1={my(t)} x2={mw - mp.right} y2={my(t)} stroke="#E2E8F0" />
                      <text x={mx(t)} y={mh - 8} textAnchor="middle" className="fill-slate-400 text-[9px] font-mono">
                        {t.toFixed(1)}
                      </text>
                      <text x={mp.left - 6} y={my(t) + 3} textAnchor="end" className="fill-slate-400 text-[9px] font-mono">
                        {t.toFixed(1)}
                      </text>
                    </g>
                  ))}
                  <line
                    x1={mx(0)}
                    y1={my(0)}
                    x2={mx(1)}
                    y2={my(1)}
                    stroke="#94A3B8"
                    strokeDasharray="3 3"
                  />
                  {(['uncalibrated', 'platt', 'isotonic'] as CalibrationId[]).map((vid) => {
                    const pts = mr.variants[vid].bins.filter((b) => b.count > 0);
                    const d = pts
                      .map((b, i) => `${i === 0 ? 'M' : 'L'} ${mx(b.meanPredicted)} ${my(b.empiricalFraction)}`)
                      .join(' ');
                    return (
                      <path
                        key={vid}
                        d={d}
                        fill="none"
                        stroke={VARIANT_META[vid].color}
                        strokeWidth={1.8}
                        strokeDasharray={VARIANT_META[vid].strokeDash}
                      />
                    );
                  })}
                </svg>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};
