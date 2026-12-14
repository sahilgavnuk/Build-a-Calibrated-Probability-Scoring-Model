export type DatasetId = 'healthcare' | 'finance' | 'marketing' | 'custom';

export type ModelId = 'logistic' | 'random_forest' | 'naive_bayes';

export type CalibrationId = 'uncalibrated' | 'platt' | 'isotonic';

export type BinningStrategy = 'uniform' | 'quantile';

export interface DatasetRow {
  id: number;
  features: number[];
  label: 0 | 1;
  trueProb?: number;
}

export interface DatasetBundle {
  id: DatasetId;
  name: string;
  domain: string;
  targetName: string;
  positiveLabel: string;
  negativeLabel: string;
  description: string;
  featureNames: string[];
  train: DatasetRow[];
  calib: DatasetRow[];
  test: DatasetRow[];
  baseRate: number;
  defaultCosts: {
    interventionCost: number;
    missedPositiveLoss: number;
    interventionBenefit: number;
    threshold: number;
  };
}

export interface ReliabilityBin {
  binIndex: number;
  lower: number;
  upper: number;
  midpoint: number;
  count: number;
  meanPredicted: number;
  empiricalFraction: number;
  gap: number; // |empiricalFraction - meanPredicted|
  signedGap: number; // empiricalFraction - meanPredicted (+ = underconfident, - = overconfident)
  ciLow: number;
  ciHigh: number;
}

export interface CalibrationMetrics {
  ece: number;
  mce: number;
  brierScore: number;
  brierReliability: number;
  brierResolution: number;
  brierUncertainty: number;
  logLoss: number;
  rocAuc: number;
  accuracyAt50: number;
}

export interface CalibratedVariantResult {
  calibrationId: CalibrationId;
  label: string;
  testProbs: number[];
  bins: ReliabilityBin[];
  metrics: CalibrationMetrics;
  histogram: { lower: number; upper: number; count: number; posCount: number }[];
  mappingCurve: { raw: number; calibrated: number }[];
  paramsSummary: string;
}

export interface ModelExperimentResult {
  modelId: ModelId;
  modelName: string;
  modelFamily: string;
  trainTimeMs: number;
  variants: Record<CalibrationId, CalibratedVariantResult>;
}

export interface ExperimentConfig {
  datasetId: DatasetId;
  sampleSize: number;
  calibFraction: number;
  nBins: number;
  binningStrategy: BinningStrategy;
  rfTrees: number;
  rfMaxDepth: number;
  lrRegularization: number;
  seed: number;
}

export interface ExperimentOutput {
  dataset: DatasetBundle;
  models: Record<ModelId, ModelExperimentResult>;
  config: ExperimentConfig;
  computedAt: string;
}
