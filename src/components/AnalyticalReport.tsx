import React from 'react';
import { CalibrationId, ExperimentOutput, ModelId } from '../ml/types';

interface AnalyticalReportProps {
  experiment: ExperimentOutput;
  onExportMarkdown: () => void;
  onExportCsv: () => void;
}

export const AnalyticalReport: React.FC<AnalyticalReportProps> = ({
  experiment,
  onExportMarkdown,
  onExportCsv,
}) => {
  const { dataset, models, config } = experiment;
  const lr = models.logistic;
  const rf = models.random_forest;
  const nb = models.naive_bayes;

  const findBestVariant = (m: typeof lr) => {
    const candidates: CalibrationId[] = ['uncalibrated', 'platt', 'isotonic'];
    return candidates.reduce((best, curr) =>
      m.variants[curr].metrics.ece < m.variants[best].metrics.ece ? curr : best
    );
  };

  const rfBest = findBestVariant(rf);
  const nbBest = findBestVariant(nb);
  const lrBest = findBestVariant(lr);

  const rfRawEce = rf.variants.uncalibrated.metrics.ece;
  const rfBestEce = rf.variants[rfBest].metrics.ece;
  const rfEceReduction = rfRawEce > 0 ? ((rfRawEce - rfBestEce) / rfRawEce) * 100 : 0;

  const nbRawEce = nb.variants.uncalibrated.metrics.ece;
  const nbBestEce = nb.variants[nbBest].metrics.ece;
  const nbEceReduction = nbRawEce > 0 ? ((nbRawEce - nbBestEce) / nbRawEce) * 100 : 0;

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-6">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 pb-5 border-b border-slate-200">
          <div>
            <h2 className="text-xl font-semibold text-slate-900">
              Probability Calibration Findings &amp; Technical Report
            </h2>
            <p className="text-sm text-slate-600 mt-1">
              Empirical evaluation on {dataset.name} ({dataset.test.length.toLocaleString()} held-out test records · Base rate {(dataset.baseRate * 100).toFixed(1)}%)
            </p>
          </div>
          <div className="flex items-center gap-2 shrink-0 no-print">
            <button
              type="button"
              onClick={onExportCsv}
              className="px-3.5 py-2 text-xs font-medium border border-slate-300 text-slate-700 bg-white rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
            >
              Download Test Scores (CSV)
            </button>
            <button
              type="button"
              onClick={onExportMarkdown}
              className="px-3.5 py-2 text-xs font-medium bg-slate-900 text-white rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
            >
              Download Report (.md)
            </button>
          </div>
        </div>

        {/* Section 1: Executive Summary */}
        <section className="py-5 border-b border-slate-200 space-y-3">
          <h3 className="text-base font-semibold text-slate-900">
            01. Executive Summary &amp; Key Empirical Findings
          </h3>
          <p className="text-sm text-slate-700 leading-relaxed max-w-4xl">
            On the <strong>{dataset.name}</strong> dataset ({dataset.train.length.toLocaleString()} training,{' '}
            {dataset.calib.length.toLocaleString()} calibration, and {dataset.test.length.toLocaleString()} test
            instances), we trained three distinct classifiers—<strong>Logistic Regression</strong> (ROC-AUC{' '}
            <span className="font-mono tabular-nums">{lr.variants.uncalibrated.metrics.rocAuc.toFixed(3)}</span>),{' '}
            <strong>Random Forest</strong> (ROC-AUC{' '}
            <span className="font-mono tabular-nums">{rf.variants.uncalibrated.metrics.rocAuc.toFixed(3)}</span>), and{' '}
            <strong>Gaussian Naive Bayes</strong> (ROC-AUC{' '}
            <span className="font-mono tabular-nums">{nb.variants.uncalibrated.metrics.rocAuc.toFixed(3)}</span>)—and
            applied post-hoc <strong>Platt Scaling</strong> and <strong>Isotonic Regression (PAVA)</strong> on the
            held-out calibration split.
          </p>
          <p className="text-sm text-slate-700 leading-relaxed max-w-4xl">
            While tree ensembles and generative models often rank instances competitively, their raw scores exhibit
            systematic probability distortion. Applying post-hoc calibration reduced Random Forest Expected Calibration
            Error (ECE) from{' '}
            <span className="font-mono tabular-nums font-medium">{(rfRawEce * 100).toFixed(2)}%</span> to{' '}
            <span className="font-mono tabular-nums font-medium text-emerald-700">
              {(rfBestEce * 100).toFixed(2)}%
            </span>{' '}
            ({rfEceReduction.toFixed(1)}% relative reduction via {rf.variants[rfBest].label}), and reduced Naive Bayes
            ECE from <span className="font-mono tabular-nums font-medium">{(nbRawEce * 100).toFixed(2)}%</span> to{' '}
            <span className="font-mono tabular-nums font-medium text-emerald-700">
              {(nbBestEce * 100).toFixed(2)}%
            </span>{' '}
            ({nbEceReduction.toFixed(1)}% relative reduction via {nb.variants[nbBest].label}), while strictly preserving
            discrimination rank order (ROC-AUC).
          </p>
        </section>

        {/* Section 2: Quantitative Benchmark Matrix */}
        <section className="py-5 border-b border-slate-200">
          <h3 className="text-base font-semibold text-slate-900 mb-3">
            02. Full Benchmark Matrix (Held-Out Test Split, {config.nBins} {config.binningStrategy} bins)
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-xs text-slate-500">
                  <th className="py-2.5 pr-4 font-medium">Model</th>
                  <th className="py-2.5 px-3 font-medium">Calibration</th>
                  <th className="py-2.5 px-3 font-medium text-right">ECE</th>
                  <th className="py-2.5 px-3 font-medium text-right">MCE</th>
                  <th className="py-2.5 px-3 font-medium text-right">Brier Score</th>
                  <th className="py-2.5 px-3 font-medium text-right">Reliability</th>
                  <th className="py-2.5 px-3 font-medium text-right">Resolution</th>
                  <th className="py-2.5 px-3 font-medium text-right">Log Loss</th>
                  <th className="py-2.5 pl-3 font-medium text-right">ROC-AUC</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-xs">
                {(['logistic', 'random_forest', 'naive_bayes'] as ModelId[]).map((mid) => {
                  const mr = models[mid];
                  const bestCid = findBestVariant(mr);
                  return (['uncalibrated', 'platt', 'isotonic'] as CalibrationId[]).map((cid, idx) => {
                    const v = mr.variants[cid];
                    const m = v.metrics;
                    const isBestEce = cid === bestCid;
                    return (
                      <tr key={`${mid}-${cid}`} className={idx === 0 ? 'bg-slate-50/50' : 'bg-white'}>
                        <td className="py-2.5 pr-4 font-medium text-slate-900 whitespace-nowrap">
                          {idx === 0 ? mr.modelName : ''}
                        </td>
                        <td className="py-2.5 px-3 text-slate-700 whitespace-nowrap">
                          {v.label}
                          {isBestEce ? ' (Lowest ECE)' : ''}
                        </td>
                        <td
                          className={`py-2.5 px-3 text-right font-mono tabular-nums font-semibold ${
                            isBestEce ? 'text-emerald-700' : 'text-slate-800'
                          }`}
                        >
                          {(m.ece * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                          {(m.mce * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-800">
                          {m.brierScore.toFixed(4)}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">
                          {m.brierReliability.toFixed(4)}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">
                          {m.brierResolution.toFixed(4)}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-800">
                          {m.logLoss.toFixed(4)}
                        </td>
                        <td className="py-2.5 pl-3 text-right font-mono tabular-nums text-slate-800">
                          {m.rocAuc.toFixed(4)}
                        </td>
                      </tr>
                    );
                  });
                })}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-slate-500 mt-2">
            Brier Decomposition: Brier Score = Reliability − Resolution + Uncertainty (Dataset Uncertainty ={' '}
            <span className="font-mono tabular-nums">
              {lr.variants.uncalibrated.metrics.brierUncertainty.toFixed(4)}
            </span>
            ). Lower Reliability means better calibration; higher Resolution means stronger class separation.
          </p>
        </section>

        {/* Section 3: Model-Specific Behavior & Technique Comparison */}
        <section className="py-5 border-b border-slate-200 grid grid-cols-1 md:grid-cols-2 gap-6">
          <div className="space-y-2.5">
            <h3 className="text-base font-semibold text-slate-900">
              03. Why Classifiers Miscalibrate Differently
            </h3>
            <ul className="space-y-2 text-sm text-slate-700 leading-relaxed list-disc pl-5">
              <li>
                <strong>Logistic Regression</strong> optimizes log-loss directly over linear log-odds, so its baseline
                ECE (<span className="font-mono tabular-nums">{(lr.variants.uncalibrated.metrics.ece * 100).toFixed(2)}%</span>)
                is typically tight when feature effects are approximately additive; its best calibrated variant achieves{' '}
                <span className="font-mono tabular-nums">{(lr.variants[lrBest].metrics.ece * 100).toFixed(2)}%</span> ECE.
              </li>
              <li>
                <strong>Random Forest</strong> averages predictions across bootstrap CART trees with leaf smoothing.
                Variance across trees pulls predicted probabilities away from 0 and 1 toward the center, creating a
                characteristic sigmoid-shaped under-confidence curve on reliability diagrams.
              </li>
              <li>
                <strong>Gaussian Naive Bayes</strong> assumes conditional independence among correlated biomarkers or
                behavioral features, effectively double-counting shared evidence and pushing scores aggressively toward 0
                and 1 (over-confidence).
              </li>
            </ul>
          </div>

          <div className="space-y-2.5">
            <h3 className="text-base font-semibold text-slate-900">
              04. Platt Scaling vs. Isotonic Regression
            </h3>
            <ul className="space-y-2 text-sm text-slate-700 leading-relaxed list-disc pl-5">
              <li>
                <strong>Platt Scaling</strong> fits a 2-parameter logistic sigmoid over raw logits using a dedicated
                calibration fold. It excels when distortions are symmetric and monotonic (like Random Forest variance
                compression or Naive Bayes over-confidence) and resists overfitting on modest calibration sets ({dataset.calib.length}{' '}
                samples here).
              </li>
              <li>
                <strong>Isotonic Regression (PAVA)</strong> fits a non-parametric, monotonically non-decreasing step
                function without assuming a sigmoid shape. It captures asymmetric distortions cleanly, though on smaller
                calibration splits it can form coarse step plateaus.
              </li>
              <li>
                <strong>Holdout Discipline</strong>: Fitting calibrators on the same data used to train the base
                classifier causes severe overfitting—especially for Random Forests. A dedicated 3-way stratified split
                (Train / Calibration / Test) ensures unbiased generalization.
              </li>
            </ul>
          </div>
        </section>

        {/* Section 4: Importance in Decision-Making */}
        <section className="pt-5 space-y-3">
          <h3 className="text-base font-semibold text-slate-900">
            05. Why Calibrated Probabilities Matter in Real-World Decisions
          </h3>
          <p className="text-sm text-slate-700 leading-relaxed max-w-4xl">
            Ranking accuracy (ROC-AUC) only guarantees that positive cases tend to score higher than negative cases—it
            does <em>not</em> mean a score of 0.70 corresponds to a 70% event rate. Whenever organizations set operational
            probability thresholds or compute expected monetary/clinical value, uncalibrated probabilities distort
            resource allocation:
          </p>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2">
            <div className="border border-slate-200 rounded-md p-4 bg-slate-50/50">
              <h4 className="text-sm font-semibold text-slate-900 mb-1">Healthcare Triage</h4>
              <p className="text-xs text-slate-600 leading-relaxed">
                Clinicians decide whether to order invasive diagnostics or prescribe preventive therapy when patient
                risk crosses a clinical guideline threshold (e.g., ≥20%). Over-confident scores cause over-treatment;
                under-confident scores delay critical care.
              </p>
            </div>
            <div className="border border-slate-200 rounded-md p-4 bg-slate-50/50">
              <h4 className="text-sm font-semibold text-slate-900 mb-1">Fraud &amp; Credit Risk</h4>
              <p className="text-xs text-slate-600 leading-relaxed">
                Expected loss equals <span className="font-mono">P(default/fraud) × Exposure</span>. Even a 5-point
                probability bias across thousands of transactions misprices capital reserves and triggers false
                declines on legitimate customers.
              </p>
            </div>
            <div className="border border-slate-200 rounded-md p-4 bg-slate-50/50">
              <h4 className="text-sm font-semibold text-slate-900 mb-1">Retention &amp; Marketing</h4>
              <p className="text-xs text-slate-600 leading-relaxed">
                Retention offers only generate positive ROI when <span className="font-mono">P(churn) × LTV</span>{' '}
                exceeds incentive cost. Calibrated probabilities enable exact budget optimization instead of arbitrary
                top-decile heuristics.
              </p>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
};
