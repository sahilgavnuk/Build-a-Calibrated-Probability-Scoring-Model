import React, { useMemo, useRef, useState } from 'react';
import { Download, RotateCcw, Upload } from 'lucide-react';
import { AnalyticalReport } from './components/AnalyticalReport';
import { DecisionSimulator } from './components/DecisionSimulator';
import { DistributionComparison } from './components/DistributionComparison';
import { ReliabilityChart } from './components/ReliabilityChart';
import { parseCustomCsvDataset } from './ml/datasets';
import { runCalibrationExperiment } from './ml/pipeline';
import {
  BinningStrategy,
  CalibrationId,
  DatasetBundle,
  DatasetId,
  ExperimentConfig,
  ModelId,
} from './ml/types';

type ActiveView = 'reliability' | 'distributions' | 'simulator' | 'report';

const DEFAULT_CONFIG: ExperimentConfig = {
  datasetId: 'healthcare',
  sampleSize: 2400,
  calibFraction: 0.25,
  nBins: 10,
  binningStrategy: 'uniform',
  rfTrees: 35,
  rfMaxDepth: 5,
  lrRegularization: 0.05,
  seed: 42,
};

function downloadFile(filename: string, content: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export default function App() {
  const [config, setConfig] = useState<ExperimentConfig>(DEFAULT_CONFIG);
  const [customDataset, setCustomDataset] = useState<DatasetBundle | null>(null);
  const [csvError, setCsvError] = useState<string | null>(null);
  const [selectedModel, setSelectedModel] = useState<ModelId>('random_forest');
  const [activeView, setActiveView] = useState<ActiveView>('reliability');
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const experiment = useMemo(
    () => runCalibrationExperiment(config, customDataset),
    [config, customDataset]
  );

  const activeModelResult = experiment.models[selectedModel];
  const rawMetrics = activeModelResult.variants.uncalibrated.metrics;
  const plattMetrics = activeModelResult.variants.platt.metrics;
  const isoMetrics = activeModelResult.variants.isotonic.metrics;

  const bestCalId: CalibrationId =
    plattMetrics.ece <= isoMetrics.ece ? 'platt' : 'isotonic';
  const bestCalVariant = activeModelResult.variants[bestCalId];
  const bestCalMetrics = bestCalVariant.metrics;

  const eceReductionPct =
    rawMetrics.ece > 0
      ? ((rawMetrics.ece - bestCalMetrics.ece) / rawMetrics.ece) * 100
      : 0;
  const brierReductionPct =
    rawMetrics.brierScore > 0
      ? ((rawMetrics.brierScore - bestCalMetrics.brierScore) / rawMetrics.brierScore) * 100
      : 0;

  const handleCsvUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setCsvError(null);
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const text = String(reader.result ?? '');
        const parsed = parseCustomCsvDataset(
          text,
          file.name,
          config.calibFraction,
          config.seed
        );
        setCustomDataset(parsed);
        setConfig((prev) => ({ ...prev, datasetId: 'custom' }));
      } catch (err) {
        setCsvError(err instanceof Error ? err.message : 'Unable to parse CSV file.');
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleExportMarkdown = () => {
    const { dataset, models } = experiment;
    const lines: string[] = [
      `# Calibrated Probability Scoring Report`,
      ``,
      `- **Dataset**: ${dataset.name} (${dataset.domain})`,
      `- **Split**: ${dataset.train.length} Train / ${dataset.calib.length} Calibration / ${dataset.test.length} Test`,
      `- **Observed Base Rate**: ${(dataset.baseRate * 100).toFixed(2)}%`,
      `- **Binning**: ${config.nBins} ${config.binningStrategy} bins`,
      ``,
      `## Quantitative Model Comparison (Test Set)`,
      ``,
      `| Model | Calibration | ECE | MCE | Brier Score | Log Loss | ROC-AUC |`,
      `| --- | --- | ---: | ---: | ---: | ---: | ---: |`,
    ];

    (['logistic', 'random_forest', 'naive_bayes'] as ModelId[]).forEach((mid) => {
      const mr = models[mid];
      (['uncalibrated', 'platt', 'isotonic'] as CalibrationId[]).forEach((cid) => {
        const v = mr.variants[cid];
        const m = v.metrics;
        lines.push(
          `| ${mr.modelName} | ${v.label} | ${(m.ece * 100).toFixed(2)}% | ${(m.mce * 100).toFixed(2)}% | ${m.brierScore.toFixed(4)} | ${m.logLoss.toFixed(4)} | ${m.rocAuc.toFixed(4)} |`
        );
      });
    });

    lines.push(
      ``,
      `## Key Conclusions`,
      ``,
      `1. **Ranking vs. Calibration**: ROC-AUC measures rank separation, whereas ECE and Brier Score measure whether predicted probabilities match true empirical event frequencies.`,
      `2. **Tree & Generative Distortion**: Random Forests often exhibit under-confident probability compression toward 0.5 due to bagging variance, while Naive Bayes exhibits over-confident scores near 0 and 1 when features correlate.`,
      `3. **Decision Trustworthiness**: Calibrated probabilities ensure fixed operational thresholds (e.g., Bayes optimal risk cutoffs) yield accurate expected-value estimates in healthcare, fraud prevention, and retention campaigns.`
    );

    downloadFile(
      `calibration-report-${dataset.id}.md`,
      lines.join('\n'),
      'text/markdown;charset=utf-8'
    );
  };

  const handleExportCsv = () => {
    const { dataset, models } = experiment;
    const headers = [
      'id',
      'observed_label',
      'lr_raw',
      'lr_platt',
      'lr_isotonic',
      'rf_raw',
      'rf_platt',
      'rf_isotonic',
      'nb_raw',
      'nb_platt',
      'nb_isotonic',
    ];
    const rows = dataset.test.map((r, i) =>
      [
        r.id,
        r.label,
        models.logistic.variants.uncalibrated.testProbs[i].toFixed(6),
        models.logistic.variants.platt.testProbs[i].toFixed(6),
        models.logistic.variants.isotonic.testProbs[i].toFixed(6),
        models.random_forest.variants.uncalibrated.testProbs[i].toFixed(6),
        models.random_forest.variants.platt.testProbs[i].toFixed(6),
        models.random_forest.variants.isotonic.testProbs[i].toFixed(6),
        models.naive_bayes.variants.uncalibrated.testProbs[i].toFixed(6),
        models.naive_bayes.variants.platt.testProbs[i].toFixed(6),
        models.naive_bayes.variants.isotonic.testProbs[i].toFixed(6),
      ].join(',')
    );

    downloadFile(
      `calibrated-predictions-${dataset.id}.csv`,
      [headers.join(','), ...rows].join('\n'),
      'text/csv;charset=utf-8'
    );
  };

  const navItems: { id: ActiveView; label: string }[] = [
    { id: 'reliability', label: 'Reliability' },
    { id: 'distributions', label: 'Distributions' },
    { id: 'simulator', label: 'Simulator' },
    { id: 'report', label: 'Report' },
  ];

  const totalCount =
    experiment.dataset.train.length +
    experiment.dataset.calib.length +
    experiment.dataset.test.length;
  const calibPct = Math.round(config.calibFraction * 100);
  const testPct = 55 - calibPct;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Three-Zone Top Bar Contract */}
      <header className="bg-white border-b border-slate-200 px-6 py-3.5 flex items-center justify-between gap-8 sticky top-0 z-20">
        {/* Zone 1: Single-line Wordmark */}
        <a
          href="#top"
          onClick={(e) => {
            e.preventDefault();
            setActiveView('reliability');
          }}
          className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
        >
          Calibration Workbench
        </a>

        {/* Zone 2: 4 single-line text nav links */}
        <nav className="hidden md:flex items-center gap-6 text-sm font-medium">
          {navItems.map((item) => {
            const isActive = activeView === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveView(item.id)}
                className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  isActive
                    ? 'border-blue-600 text-slate-900'
                    : 'border-transparent text-slate-600 hover:text-slate-900 hover:border-slate-300'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: 1 primary action */}
        <div className="shrink-0">
          <button
            type="button"
            onClick={handleExportMarkdown}
            className="px-4 py-2 text-xs font-medium text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 inline-flex items-center gap-1.5 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            Export Report
          </button>
        </div>
      </header>

      {/* Mobile View Switcher */}
      <div className="md:hidden bg-white border-b border-slate-200 px-4 py-2 flex items-center gap-2 overflow-x-auto">
        {navItems.map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => setActiveView(item.id)}
            className={`px-3 py-1.5 text-xs font-medium rounded-md whitespace-nowrap shrink-0 ${
              activeView === item.id
                ? 'bg-slate-900 text-white'
                : 'bg-slate-100 text-slate-700'
            }`}
          >
            {item.label}
          </button>
        ))}
      </div>

      {/* Main Asymmetric Split Console */}
      <div className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-6 flex flex-col lg:flex-row gap-6 items-start">
        {/* Left Control & Parameter Column */}
        <aside className="w-full lg:w-80 shrink-0 bg-white border border-slate-200 rounded-lg p-5 space-y-5">
          <div className="pb-3 border-b border-slate-200">
            <h1 className="text-base font-semibold text-slate-900">
              Experiment Controls
            </h1>
            <p className="text-xs text-slate-500 mt-0.5">
              Configure dataset, base classifiers, and post-hoc calibration parameters.
            </p>
          </div>

          {/* Dataset Selection */}
          <div className="space-y-2.5">
            <label className="block text-xs font-semibold text-slate-700">
              Benchmark Dataset
            </label>
            <div className="grid grid-cols-1 gap-1.5">
              {(
                [
                  ['healthcare', 'Clinical Risk Screening', 'Healthcare'],
                  ['finance', 'Payment Fraud Detection', 'Finance'],
                  ['marketing', 'SaaS Customer Churn', 'Marketing'],
                ] as [Exclude<DatasetId, 'custom'>, string, string][]
              ).map(([id, title, domain]) => {
                const active = config.datasetId === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => {
                      setCsvError(null);
                      setConfig((prev) => ({ ...prev, datasetId: id }));
                    }}
                    className={`w-full text-left px-3 py-2 rounded-md border text-xs transition-colors cursor-pointer ${
                      active
                        ? 'border-blue-600 bg-blue-50/50 text-slate-900 font-medium'
                        : 'border-slate-200 bg-white text-slate-700 hover:border-slate-300'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate">{title}</span>
                      <span className="text-[11px] text-slate-500 shrink-0">{domain}</span>
                    </div>
                  </button>
                );
              })}

              {customDataset && (
                <button
                  type="button"
                  onClick={() => setConfig((prev) => ({ ...prev, datasetId: 'custom' }))}
                  className={`w-full text-left px-3 py-2 rounded-md border text-xs transition-colors cursor-pointer ${
                    config.datasetId === 'custom'
                      ? 'border-blue-600 bg-blue-50/50 text-slate-900 font-medium'
                      : 'border-slate-200 bg-white text-slate-700 hover:border-slate-300'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate">{customDataset.name}</span>
                    <span className="text-[11px] text-slate-500 shrink-0">Custom CSV</span>
                  </div>
                </button>
              )}
            </div>

            <div>
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv,text/csv"
                onChange={handleCsvUpload}
                className="hidden"
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="w-full px-3 py-2 text-xs font-medium text-slate-700 bg-slate-50 border border-slate-200 rounded-md hover:bg-slate-100 transition-colors inline-flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <Upload className="w-3.5 h-3.5" aria-hidden="true" />
                Upload Custom CSV
              </button>
              {csvError && (
                <p className="mt-1.5 text-xs text-rose-700 leading-snug">{csvError}</p>
              )}
            </div>
          </div>

          {/* Dataset Volume & Split */}
          <div className="pt-4 border-t border-slate-200 space-y-3.5">
            {config.datasetId !== 'custom' && (
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="font-medium text-slate-700">Sample Size</span>
                  <span className="font-mono tabular-nums text-slate-900">
                    {config.sampleSize.toLocaleString()}
                  </span>
                </div>
                <div className="grid grid-cols-3 gap-1 bg-slate-100 p-1 rounded-md">
                  {[1200, 2400, 4000].map((sz) => (
                    <button
                      key={sz}
                      type="button"
                      onClick={() => setConfig((prev) => ({ ...prev, sampleSize: sz }))}
                      className={`py-1 text-xs font-mono tabular-nums rounded transition-colors cursor-pointer ${
                        config.sampleSize === sz
                          ? 'bg-white text-slate-900 font-medium shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {sz.toLocaleString()}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="font-medium text-slate-700">Calibration Fold Share</span>
                <span className="font-mono tabular-nums text-slate-900">{calibPct}%</span>
              </div>
              <div className="grid grid-cols-3 gap-1 bg-slate-100 p-1 rounded-md">
                {[0.2, 0.25, 0.3].map((cf) => (
                  <button
                    key={cf}
                    type="button"
                    onClick={() => setConfig((prev) => ({ ...prev, calibFraction: cf }))}
                    className={`py-1 text-xs font-mono tabular-nums rounded transition-colors cursor-pointer ${
                      config.calibFraction === cf
                        ? 'bg-white text-slate-900 font-medium shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {Math.round(cf * 100)}%
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Model Hyperparameters */}
          <div className="pt-4 border-t border-slate-200 space-y-3.5">
            <h2 className="text-xs font-semibold text-slate-700">Model Hyperparameters</h2>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="rf-trees" className="text-slate-600">
                  Random Forest Trees
                </label>
                <span className="font-mono tabular-nums text-slate-900">{config.rfTrees}</span>
              </div>
              <input
                id="rf-trees"
                type="range"
                min={15}
                max={60}
                step={5}
                value={config.rfTrees}
                onChange={(e) =>
                  setConfig((prev) => ({ ...prev, rfTrees: Number(e.target.value) }))
                }
                className="w-full accent-blue-600 cursor-pointer"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="rf-depth" className="text-slate-600">
                  Tree Max Depth
                </label>
                <span className="font-mono tabular-nums text-slate-900">{config.rfMaxDepth}</span>
              </div>
              <input
                id="rf-depth"
                type="range"
                min={3}
                max={7}
                step={1}
                value={config.rfMaxDepth}
                onChange={(e) =>
                  setConfig((prev) => ({ ...prev, rfMaxDepth: Number(e.target.value) }))
                }
                className="w-full accent-blue-600 cursor-pointer"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="lr-l2" className="text-slate-600">
                  Logistic L2 Penalty (λ)
                </label>
                <span className="font-mono tabular-nums text-slate-900">
                  {config.lrRegularization.toFixed(2)}
                </span>
              </div>
              <input
                id="lr-l2"
                type="range"
                min={0.01}
                max={0.4}
                step={0.01}
                value={config.lrRegularization}
                onChange={(e) =>
                  setConfig((prev) => ({ ...prev, lrRegularization: Number(e.target.value) }))
                }
                className="w-full accent-blue-600 cursor-pointer"
              />
            </div>
          </div>

          {/* Reliability Evaluation Settings */}
          <div className="pt-4 border-t border-slate-200 space-y-3.5">
            <h2 className="text-xs font-semibold text-slate-700">Reliability Evaluation</h2>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-slate-600">Histogram / ECE Bins</span>
                <span className="font-mono tabular-nums text-slate-900">{config.nBins}</span>
              </div>
              <div className="grid grid-cols-4 gap-1 bg-slate-100 p-1 rounded-md">
                {[5, 10, 15, 20].map((nb) => (
                  <button
                    key={nb}
                    type="button"
                    onClick={() => setConfig((prev) => ({ ...prev, nBins: nb }))}
                    className={`py-1 text-xs font-mono tabular-nums rounded transition-colors cursor-pointer ${
                      config.nBins === nb
                        ? 'bg-white text-slate-900 font-medium shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {nb}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-slate-600">Binning Strategy</span>
              </div>
              <div className="grid grid-cols-2 gap-1 bg-slate-100 p-1 rounded-md">
                {(
                  [
                    ['uniform', 'Uniform'],
                    ['quantile', 'Quantile'],
                  ] as [BinningStrategy, string][]
                ).map(([strat, label]) => (
                  <button
                    key={strat}
                    type="button"
                    onClick={() =>
                      setConfig((prev) => ({ ...prev, binningStrategy: strat }))
                    }
                    className={`py-1 text-xs font-medium rounded transition-colors cursor-pointer ${
                      config.binningStrategy === strat
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Retrain / New Seed Action */}
          <div className="pt-4 border-t border-slate-200 flex items-center gap-2">
            <button
              type="button"
              onClick={() => setConfig((prev) => ({ ...prev, seed: prev.seed + 1 }))}
              className="flex-1 px-3 py-2 text-xs font-medium bg-blue-600 text-white rounded-md hover:bg-blue-700 transition-colors inline-flex items-center justify-center gap-1.5 whitespace-nowrap cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              Resample &amp; Retrain
            </button>
          </div>
        </aside>

        {/* Main Viewport Stage */}
        <main className="flex-1 min-w-0 w-full space-y-6">
          {/* Context Header & Model Segmented Control */}
          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
            <div className="flex flex-col xl:flex-row xl:items-center xl:justify-between gap-4">
              <div className="space-y-1">
                <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
                  <span>{experiment.dataset.domain}</span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono tabular-nums">
                    {totalCount.toLocaleString()} instances
                  </span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono tabular-nums">
                    45% / {calibPct}% / {testPct}% split
                  </span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono tabular-nums">
                    Base rate {(experiment.dataset.baseRate * 100).toFixed(1)}%
                  </span>
                </div>
                <h2 className="text-xl font-semibold text-slate-900">
                  {experiment.dataset.name}
                </h2>
                <p className="text-sm text-slate-600 max-w-3xl">
                  {experiment.dataset.description}
                </p>
              </div>

              {/* Active Model Selector */}
              <div className="flex flex-wrap items-center gap-1 bg-slate-100 p-1 rounded-lg self-start shrink-0">
                {(
                  [
                    ['logistic', 'Logistic Regression'],
                    ['random_forest', 'Random Forest'],
                    ['naive_bayes', 'Gaussian Naive Bayes'],
                  ] as [ModelId, string][]
                ).map(([mid, label]) => (
                  <button
                    key={mid}
                    type="button"
                    onClick={() => setSelectedModel(mid)}
                    className={`px-3.5 py-2 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      selectedModel === mid
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {/* 4-Column Full-Width KPI Strip */}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 pt-4 border-t border-slate-200">
              <div>
                <div className="text-xs text-slate-500">Uncalibrated ECE</div>
                <div className="text-2xl font-mono tabular-nums font-semibold text-rose-700 mt-0.5">
                  {(rawMetrics.ece * 100).toFixed(2)}
                  <span className="text-xs font-normal text-slate-400 ml-1">%</span>
                </div>
                <div className="text-xs font-mono tabular-nums text-slate-500 mt-0.5">
                  MCE: {(rawMetrics.mce * 100).toFixed(1)}%
                </div>
              </div>

              <div>
                <div className="text-xs text-slate-500">
                  Best Calibrated ECE ({bestCalVariant.label})
                </div>
                <div className="text-2xl font-mono tabular-nums font-semibold text-emerald-700 mt-0.5">
                  {(bestCalMetrics.ece * 100).toFixed(2)}
                  <span className="text-xs font-normal text-slate-400 ml-1">%</span>
                </div>
                <div className="text-xs font-mono tabular-nums text-emerald-700 mt-0.5">
                  {eceReductionPct >= 0
                    ? `▼ ${eceReductionPct.toFixed(1)}% relative error drop`
                    : `▲ ${Math.abs(eceReductionPct).toFixed(1)}% delta`}
                </div>
              </div>

              <div>
                <div className="text-xs text-slate-500">Brier Score (Uncal → Cal)</div>
                <div className="text-2xl font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                  {bestCalMetrics.brierScore.toFixed(4)}
                </div>
                <div className="text-xs font-mono tabular-nums text-slate-500 mt-0.5">
                  From {rawMetrics.brierScore.toFixed(4)} ({brierReductionPct >= 0 ? '▼' : '▲'}{' '}
                  {Math.abs(brierReductionPct).toFixed(1)}%)
                </div>
              </div>

              <div>
                <div className="text-xs text-slate-500">Discrimination (ROC-AUC)</div>
                <div className="text-2xl font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                  {rawMetrics.rocAuc.toFixed(3)}
                </div>
                <div className="text-xs font-mono tabular-nums text-slate-500 mt-0.5">
                  Log Loss: {rawMetrics.logLoss.toFixed(3)} → {bestCalMetrics.logLoss.toFixed(3)}
                </div>
              </div>
            </div>
          </div>

          {/* Active Workspace Section */}
          {activeView === 'reliability' && (
            <ReliabilityChart
              modelResult={activeModelResult}
              allModels={experiment.models}
              onSelectModel={setSelectedModel}
            />
          )}

          {activeView === 'distributions' && (
            <DistributionComparison
              modelResult={activeModelResult}
              testRows={experiment.dataset.test}
              positiveLabel={experiment.dataset.positiveLabel}
              negativeLabel={experiment.dataset.negativeLabel}
            />
          )}

          {activeView === 'simulator' && (
            <DecisionSimulator
              modelResult={activeModelResult}
              dataset={experiment.dataset}
            />
          )}

          {activeView === 'report' && (
            <AnalyticalReport
              experiment={experiment}
              onExportMarkdown={handleExportMarkdown}
              onExportCsv={handleExportCsv}
            />
          )}
        </main>
      </div>
    </div>
  );
}
