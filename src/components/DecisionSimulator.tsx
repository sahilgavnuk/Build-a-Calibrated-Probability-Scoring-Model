import React, { useEffect, useMemo, useState } from 'react';
import { evaluateThresholdDecision } from '../ml/metrics';
import { CalibrationId, DatasetBundle, ModelExperimentResult } from '../ml/types';

interface DecisionSimulatorProps {
  modelResult: ModelExperimentResult;
  dataset: DatasetBundle;
}

export const DecisionSimulator: React.FC<DecisionSimulatorProps> = ({ modelResult, dataset }) => {
  const [threshold, setThreshold] = useState<number>(dataset.defaultCosts.threshold);
  const [interventionCost, setInterventionCost] = useState<number>(
    dataset.defaultCosts.interventionCost
  );
  const [missedPositiveLoss, setMissedPositiveLoss] = useState<number>(
    dataset.defaultCosts.missedPositiveLoss
  );
  const [interventionBenefit, setInterventionBenefit] = useState<number>(
    dataset.defaultCosts.interventionBenefit
  );

  // Sync realistic domain cost defaults when dataset changes
  useEffect(() => {
    setThreshold(dataset.defaultCosts.threshold);
    setInterventionCost(dataset.defaultCosts.interventionCost);
    setMissedPositiveLoss(dataset.defaultCosts.missedPositiveLoss);
    setInterventionBenefit(dataset.defaultCosts.interventionBenefit);
  }, [dataset]);

  const testLabels = useMemo(() => dataset.test.map((r) => r.label), [dataset.test]);

  // Theoretical Bayes-optimal probability threshold for this payoff matrix
  const bayesOptimalThreshold = useMemo(() => {
    const denom = Math.max(1, interventionBenefit + missedPositiveLoss);
    return Math.min(0.95, Math.max(0.05, interventionCost / denom));
  }, [interventionCost, interventionBenefit, missedPositiveLoss]);

  const impacts = useMemo(() => {
    return {
      uncalibrated: evaluateThresholdDecision(
        modelResult.variants.uncalibrated.testProbs,
        testLabels,
        threshold,
        interventionCost,
        missedPositiveLoss,
        interventionBenefit
      ),
      platt: evaluateThresholdDecision(
        modelResult.variants.platt.testProbs,
        testLabels,
        threshold,
        interventionCost,
        missedPositiveLoss,
        interventionBenefit
      ),
      isotonic: evaluateThresholdDecision(
        modelResult.variants.isotonic.testProbs,
        testLabels,
        threshold,
        interventionCost,
        missedPositiveLoss,
        interventionBenefit
      ),
    };
  }, [modelResult, testLabels, threshold, interventionCost, missedPositiveLoss, interventionBenefit]);

  // Sweep Expected Value per case across thresholds 0.05..0.90
  const evSweep = useMemo(() => {
    const pts: {
      t: number;
      uncalibrated: number;
      platt: number;
      isotonic: number;
    }[] = [];
    for (let pct = 5; pct <= 90; pct += 5) {
      const t = pct / 100;
      pts.push({
        t,
        uncalibrated: evaluateThresholdDecision(
          modelResult.variants.uncalibrated.testProbs,
          testLabels,
          t,
          interventionCost,
          missedPositiveLoss,
          interventionBenefit
        ).expectedValuePerCase,
        platt: evaluateThresholdDecision(
          modelResult.variants.platt.testProbs,
          testLabels,
          t,
          interventionCost,
          missedPositiveLoss,
          interventionBenefit
        ).expectedValuePerCase,
        isotonic: evaluateThresholdDecision(
          modelResult.variants.isotonic.testProbs,
          testLabels,
          t,
          interventionCost,
          missedPositiveLoss,
          interventionBenefit
        ).expectedValuePerCase,
      });
    }
    return pts;
  }, [modelResult, testLabels, interventionCost, missedPositiveLoss, interventionBenefit]);

  const svgW = 640;
  const svgH = 290;
  const pad = { top: 20, right: 24, bottom: 38, left: 66 };
  const plotW = svgW - pad.left - pad.right;
  const plotH = svgH - pad.top - pad.bottom;

  const { minEv, maxEv } = useMemo(() => {
    let mn = Infinity;
    let mx = -Infinity;
    for (const p of evSweep) {
      mn = Math.min(mn, p.uncalibrated, p.platt, p.isotonic);
      mx = Math.max(mx, p.uncalibrated, p.platt, p.isotonic);
    }
    const span = Math.max(10, mx - mn);
    return { minEv: mn - span * 0.1, maxEv: mx + span * 0.1 };
  }, [evSweep]);

  const xPos = (t: number) => pad.left + ((t - 0.05) / 0.85) * plotW;
  const yPos = (ev: number) => pad.top + (1 - (ev - minEv) / (maxEv - minEv)) * plotH;

  const fmtDollar = (val: number) => {
    const sign = val < 0 ? '-' : '';
    return `${sign}$${Math.abs(Math.round(val)).toLocaleString()}`;
  };

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3 pb-4 border-b border-slate-200">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">
              Threshold Risk &amp; Expected-Value Decision Simulator
            </h2>
            <p className="text-sm text-slate-600 mt-0.5">
              Evaluate how probability calibration impacts real operational decisions in {dataset.domain} ({modelResult.modelName}).
            </p>
          </div>
          <button
            type="button"
            onClick={() => setThreshold(Number(bayesOptimalThreshold.toFixed(2)))}
            className="px-3.5 py-2 text-xs font-medium bg-slate-900 text-white rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 self-start"
          >
            Set Bayes Optimal Threshold ({(bayesOptimalThreshold * 100).toFixed(1)}%)
          </button>
        </div>

        {/* Threshold + Payoff Controls */}
        <div className="grid grid-cols-1 md:grid-cols-4 gap-5 py-5 border-b border-slate-200">
          <div>
            <div className="flex items-center justify-between text-xs mb-1.5">
              <label htmlFor="sim-threshold" className="font-medium text-slate-700">
                Action Threshold (P ≥ τ)
              </label>
              <span className="font-mono tabular-nums font-semibold text-blue-700">
                {(threshold * 100).toFixed(0)}%
              </span>
            </div>
            <input
              id="sim-threshold"
              type="range"
              min={0.05}
              max={0.9}
              step={0.01}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="w-full accent-blue-600 cursor-pointer"
            />
            <div className="flex justify-between text-[11px] font-mono text-slate-400 mt-1">
              <span>5%</span>
              <span>Bayes τ* = {(bayesOptimalThreshold * 100).toFixed(1)}%</span>
              <span>90%</span>
            </div>
          </div>

          <div>
            <label htmlFor="sim-cost" className="block text-xs font-medium text-slate-700 mb-1.5">
              Action Cost ($ / case)
            </label>
            <input
              id="sim-cost"
              type="number"
              min={1}
              step={10}
              value={interventionCost}
              onChange={(e) => setInterventionCost(Math.max(1, Number(e.target.value) || 0))}
              className="w-full px-3 py-1.5 text-sm font-mono tabular-nums border border-slate-300 rounded-md bg-white text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
          </div>

          <div>
            <label htmlFor="sim-benefit" className="block text-xs font-medium text-slate-700 mb-1.5">
              True-Positive Save Value ($)
            </label>
            <input
              id="sim-benefit"
              type="number"
              min={0}
              step={50}
              value={interventionBenefit}
              onChange={(e) => setInterventionBenefit(Math.max(0, Number(e.target.value) || 0))}
              className="w-full px-3 py-1.5 text-sm font-mono tabular-nums border border-slate-300 rounded-md bg-white text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
          </div>

          <div>
            <label htmlFor="sim-miss" className="block text-xs font-medium text-slate-700 mb-1.5">
              Missed Positive Loss ($)
            </label>
            <input
              id="sim-miss"
              type="number"
              min={0}
              step={50}
              value={missedPositiveLoss}
              onChange={(e) => setMissedPositiveLoss(Math.max(0, Number(e.target.value) || 0))}
              className="w-full px-3 py-1.5 text-sm font-mono tabular-nums border border-slate-300 rounded-md bg-white text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
          </div>
        </div>

        {/* Impact Comparison Grid */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5 py-5 border-b border-slate-200">
          {(
            [
              ['uncalibrated', 'Uncalibrated', 'text-rose-700'],
              ['platt', 'Platt Scaling', 'text-blue-700'],
              ['isotonic', 'Isotonic Regression', 'text-emerald-700'],
            ] as [CalibrationId, string, string][]
          ).map(([cid, label, tone]) => {
            const imp = impacts[cid];
            const probTrustGap = imp.actualPositiveAmongFlagged - imp.predictedAvgAmongFlagged;
            return (
              <div key={cid} className="border border-slate-200 rounded-lg p-4 bg-slate-50/50">
                <div className="flex items-center justify-between pb-2.5 border-b border-slate-200">
                  <h3 className={`text-sm font-semibold ${tone}`}>{label}</h3>
                  <span className="text-xs font-mono tabular-nums text-slate-600">
                    Flagged: {imp.flaggedCount} ({(imp.flaggedRate * 100).toFixed(1)}%)
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-3 mt-3">
                  <div>
                    <div className="text-[11px] text-slate-500">Expected Value / Case</div>
                    <div className="text-lg font-mono tabular-nums font-semibold text-slate-900">
                      {fmtDollar(imp.expectedValuePerCase)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-slate-500">Total Test Net Value</div>
                    <div className="text-lg font-mono tabular-nums font-semibold text-slate-900">
                      {fmtDollar(imp.expectedValueTotal)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-slate-500">Predicted Avg (Flagged)</div>
                    <div className="text-sm font-mono tabular-nums font-medium text-slate-800">
                      {imp.flaggedCount > 0 ? `${(imp.predictedAvgAmongFlagged * 100).toFixed(1)}%` : '—'}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-slate-500">Observed Rate (Flagged)</div>
                    <div className="text-sm font-mono tabular-nums font-medium text-slate-800">
                      {imp.flaggedCount > 0 ? `${(imp.actualPositiveAmongFlagged * 100).toFixed(1)}%` : '—'}
                    </div>
                  </div>
                </div>

                <div className="mt-3 pt-2.5 border-t border-slate-200 flex items-center justify-between text-xs font-mono tabular-nums text-slate-600">
                  <span>
                    TP {imp.tp} · FP {imp.fp} · FN {imp.fn}
                  </span>
                  {imp.flaggedCount > 0 && (
                    <span
                      className={
                        Math.abs(probTrustGap) > 0.06
                          ? 'text-rose-600 font-medium'
                          : 'text-emerald-700 font-medium'
                      }
                    >
                      Bias: {probTrustGap >= 0 ? '+' : ''}
                      {(probTrustGap * 100).toFixed(1)} pp
                    </span>
                  )}
                </div>
              </div>
            );
          })}
        </div>

        {/* Expected Value Curve across Thresholds */}
        <div className="pt-5">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Expected Value per Case Across Probability Thresholds
              </h3>
              <p className="text-xs text-slate-600">
                Using a fixed Bayes-optimal threshold ({(bayesOptimalThreshold * 100).toFixed(1)}%), calibrated probabilities align action triggers with true cost ratios.
              </p>
            </div>
            <span className="text-xs font-mono text-slate-500">
              Dashed Red = Uncalibrated · Blue = Platt · Green = Isotonic
            </span>
          </div>

          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            className="w-full h-auto border border-slate-200 rounded bg-slate-50/40"
            role="img"
            aria-label="Expected value per case across probability thresholds"
          >
            {[0, 0.25, 0.5, 0.75, 1].map((f) => {
              const val = minEv + f * (maxEv - minEv);
              const y = yPos(val);
              return (
                <g key={f}>
                  <line x1={pad.left} y1={y} x2={svgW - pad.right} y2={y} stroke="#E2E8F0" />
                  <text
                    x={pad.left - 8}
                    y={y + 3}
                    textAnchor="end"
                    className="fill-slate-500 text-[10px] font-mono tabular-nums"
                  >
                    {fmtDollar(val)}
                  </text>
                </g>
              );
            })}

            {[0.1, 0.3, 0.5, 0.7, 0.9].map((t) => (
              <g key={t}>
                <line x1={xPos(t)} y1={pad.top} x2={xPos(t)} y2={svgH - pad.bottom} stroke="#F1F5F9" />
                <text
                  x={xPos(t)}
                  y={svgH - pad.bottom + 16}
                  textAnchor="middle"
                  className="fill-slate-500 text-[10px] font-mono tabular-nums"
                >
                  {(t * 100).toFixed(0)}%
                </text>
              </g>
            ))}

            {/* Bayes Optimal Marker */}
            <line
              x1={xPos(bayesOptimalThreshold)}
              y1={pad.top}
              x2={xPos(bayesOptimalThreshold)}
              y2={svgH - pad.bottom}
              stroke="#0F172A"
              strokeWidth={1.25}
              strokeDasharray="3 3"
            />
            <text
              x={xPos(bayesOptimalThreshold) + 4}
              y={pad.top + 12}
              className="fill-slate-700 text-[10px] font-mono"
            >
              Bayes τ* ({(bayesOptimalThreshold * 100).toFixed(0)}%)
            </text>

            {/* Current Active Threshold */}
            <line
              x1={xPos(threshold)}
              y1={pad.top}
              x2={xPos(threshold)}
              y2={svgH - pad.bottom}
              stroke="#2563EB"
              strokeWidth={1.5}
            />

            {/* Curves */}
            <path
              d={evSweep
                .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xPos(p.t)} ${yPos(p.uncalibrated)}`)
                .join(' ')}
              fill="none"
              stroke="#DC2626"
              strokeWidth={2}
              strokeDasharray="5 4"
            />
            <path
              d={evSweep
                .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xPos(p.t)} ${yPos(p.platt)}`)
                .join(' ')}
              fill="none"
              stroke="#2563EB"
              strokeWidth={2.2}
            />
            <path
              d={evSweep
                .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xPos(p.t)} ${yPos(p.isotonic)}`)
                .join(' ')}
              fill="none"
              stroke="#059669"
              strokeWidth={2.2}
            />

            <text
              x={pad.left + plotW / 2}
              y={svgH - 6}
              textAnchor="middle"
              className="fill-slate-700 text-[11px] font-medium"
            >
              Decision Probability Threshold (τ)
            </text>
          </svg>
        </div>
      </div>
    </div>
  );
};
