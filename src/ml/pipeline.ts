import { fitIsotonicRegression, fitPlattScaling } from './calibration';
import { generateBenchmarkDataset } from './datasets';
import {
  computeCalibrationMetrics,
  computeProbabilityHistogram,
  computeReliabilityBins,
} from './metrics';
import {
  trainGaussianNaiveBayes,
  trainLogisticRegression,
  TrainedClassifier,
  trainRandomForest,
} from './models';
import {
  CalibratedVariantResult,
  CalibrationId,
  DatasetBundle,
  ExperimentConfig,
  ExperimentOutput,
  ModelExperimentResult,
  ModelId,
} from './types';

function evaluateModel(
  modelId: ModelId,
  modelName: string,
  modelFamily: string,
  trainFn: () => TrainedClassifier,
  dataset: DatasetBundle,
  config: ExperimentConfig
): ModelExperimentResult {
  const t0 = performance.now();
  const model = trainFn();
  const trainTimeMs = Math.max(1, Math.round(performance.now() - t0));

  const calibRaw = model.predictProba(dataset.calib);
  const testRaw = model.predictProba(dataset.test);
  const calibLabels = dataset.calib.map((r) => r.label);
  const testLabels = dataset.test.map((r) => r.label);

  const platt = fitPlattScaling(calibRaw, calibLabels);
  const isotonic = fitIsotonicRegression(calibRaw, calibLabels);

  const gridInputs = Array.from({ length: 101 }, (_, i) => i / 100);
  const plattCurve = platt.calibrate(gridInputs);
  const isoCurve = isotonic.calibrate(gridInputs);

  const buildVariant = (
    calibrationId: CalibrationId,
    label: string,
    probs: number[],
    curveVals: number[],
    paramsSummary: string
  ): CalibratedVariantResult => {
    const bins = computeReliabilityBins(probs, testLabels, config.nBins, config.binningStrategy);
    const metrics = computeCalibrationMetrics(probs, testLabels, bins);
    const histogram = computeProbabilityHistogram(probs, testLabels, 20);
    const mappingCurve = gridInputs.map((raw, idx) => ({
      raw,
      calibrated: curveVals[idx],
    }));

    return {
      calibrationId,
      label,
      testProbs: probs,
      bins,
      metrics,
      histogram,
      mappingCurve,
      paramsSummary,
    };
  };

  const variants: Record<CalibrationId, CalibratedVariantResult> = {
    uncalibrated: buildVariant(
      'uncalibrated',
      'Uncalibrated',
      testRaw,
      gridInputs,
      'Identity mapping p_cal = p_raw'
    ),
    platt: buildVariant(
      'platt',
      'Platt Scaling',
      platt.calibrate(testRaw),
      plattCurve,
      platt.paramsSummary
    ),
    isotonic: buildVariant(
      'isotonic',
      'Isotonic Regression',
      isotonic.calibrate(testRaw),
      isoCurve,
      isotonic.paramsSummary
    ),
  };

  return {
    modelId,
    modelName,
    modelFamily,
    trainTimeMs,
    variants,
  };
}

export function runCalibrationExperiment(
  config: ExperimentConfig,
  customDataset?: DatasetBundle | null
): ExperimentOutput {
  const dataset: DatasetBundle =
    config.datasetId === 'custom' && customDataset
      ? customDataset
      : generateBenchmarkDataset(
          config.datasetId === 'custom' ? 'healthcare' : config.datasetId,
          config.sampleSize,
          config.calibFraction,
          config.seed
        );

  const logistic = evaluateModel(
    'logistic',
    'Logistic Regression',
    'Linear Log-Odds (L2 Regularized)',
    () => trainLogisticRegression(dataset.train, config.lrRegularization),
    dataset,
    config
  );

  const randomForest = evaluateModel(
    'random_forest',
    'Random Forest',
    `Bagged CART Ensemble (${config.rfTrees} trees, depth ${config.rfMaxDepth})`,
    () => trainRandomForest(dataset.train, config.rfTrees, config.rfMaxDepth, config.seed + 7),
    dataset,
    config
  );

  const naiveBayes = evaluateModel(
    'naive_bayes',
    'Gaussian Naive Bayes',
    'Conditional Independence Generative',
    () => trainGaussianNaiveBayes(dataset.train),
    dataset,
    config
  );

  return {
    dataset,
    models: {
      logistic,
      random_forest: randomForest,
      naive_bayes: naiveBayes,
    },
    config,
    computedAt: new Date().toISOString(),
  };
}
