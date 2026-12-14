import { clipProb } from './prng';
import { BinningStrategy, CalibrationMetrics, ReliabilityBin } from './types';

/**
 * Wilson score 95% confidence interval for empirical binomial proportion.
 */
function wilsonCI(pos: number, n: number): { low: number; high: number } {
  if (n === 0) return { low: 0, high: 0 };
  const z = 1.96;
  const p = pos / n;
  const denom = 1 + (z * z) / n;
  const center = (p + (z * z) / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return {
    low: Math.max(0, center - half),
    high: Math.min(1, center + half),
  };
}

export function computeReliabilityBins(
  probs: number[],
  labels: (0 | 1)[],
  nBins: number,
  strategy: BinningStrategy
): ReliabilityBin[] {
  const n = probs.length;
  const bins: ReliabilityBin[] = [];

  if (strategy === 'uniform') {
    for (let m = 0; m < nBins; m++) {
      const lower = m / nBins;
      const upper = (m + 1) / nBins;
      let count = 0;
      let sumP = 0;
      let sumY = 0;

      for (let i = 0; i < n; i++) {
        const p = probs[i];
        const inBin = m === nBins - 1 ? p >= lower && p <= upper : p >= lower && p < upper;
        if (inBin) {
          count++;
          sumP += p;
          sumY += labels[i];
        }
      }

      const meanPredicted = count > 0 ? sumP / count : 0.5 * (lower + upper);
      const empiricalFraction = count > 0 ? sumY / count : 0;
      const signedGap = count > 0 ? empiricalFraction - meanPredicted : 0;
      const ci = wilsonCI(sumY, count);

      bins.push({
        binIndex: m,
        lower,
        upper,
        midpoint: 0.5 * (lower + upper),
        count,
        meanPredicted,
        empiricalFraction,
        gap: Math.abs(signedGap),
        signedGap,
        ciLow: ci.low,
        ciHigh: ci.high,
      });
    }
    return bins;
  }

  // Quantile (equal-mass) binning
  const paired = probs
    .map((p, idx) => ({ p, y: labels[idx] }))
    .sort((a, b) => a.p - b.p);

  for (let m = 0; m < nBins; m++) {
    const start = Math.floor((m * n) / nBins);
    const end = Math.floor(((m + 1) * n) / nBins);
    const slice = paired.slice(start, end);
    const count = slice.length;
    let sumP = 0;
    let sumY = 0;
    for (const item of slice) {
      sumP += item.p;
      sumY += item.y;
    }
    const lower = count > 0 ? slice[0].p : m / nBins;
    const upper = count > 0 ? slice[count - 1].p : (m + 1) / nBins;
    const meanPredicted = count > 0 ? sumP / count : 0.5 * (lower + upper);
    const empiricalFraction = count > 0 ? sumY / count : 0;
    const signedGap = count > 0 ? empiricalFraction - meanPredicted : 0;
    const ci = wilsonCI(sumY, count);

    bins.push({
      binIndex: m,
      lower,
      upper,
      midpoint: meanPredicted,
      count,
      meanPredicted,
      empiricalFraction,
      gap: Math.abs(signedGap),
      signedGap,
      ciLow: ci.low,
      ciHigh: ci.high,
    });
  }

  return bins;
}

export function computeRocAuc(probs: number[], labels: (0 | 1)[]): number {
  const n = probs.length;
  let nPos = 0;
  let nNeg = 0;
  for (let i = 0; i < n; i++) {
    if (labels[i] === 1) nPos++;
    else nNeg++;
  }
  if (nPos === 0 || nNeg === 0) return 0.5;

  const sorted = probs
    .map((p, idx) => ({ p, y: labels[idx] }))
    .sort((a, b) => a.p - b.p);

  // Assign average ranks for ties (Mann-Whitney U statistic)
  let rankSumPos = 0;
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && Math.abs(sorted[j + 1].p - sorted[i].p) < 1e-12) {
      j++;
    }
    const avgRank = 0.5 * (i + 1 + (j + 1));
    for (let k = i; k <= j; k++) {
      if (sorted[k].y === 1) rankSumPos += avgRank;
    }
    i = j + 1;
  }

  return (rankSumPos - (nPos * (nPos + 1)) / 2) / (nPos * nNeg);
}

export function computeCalibrationMetrics(
  probs: number[],
  labels: (0 | 1)[],
  bins: ReliabilityBin[]
): CalibrationMetrics {
  const n = probs.length;
  let ece = 0;
  let mce = 0;

  let brierSum = 0;
  let logLossSum = 0;
  let correct = 0;
  let posTotal = 0;

  for (let i = 0; i < n; i++) {
    const p = clipProb(probs[i], 1e-6);
    const y = labels[i];
    posTotal += y;
    const diff = p - y;
    brierSum += diff * diff;
    logLossSum += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
    if ((p >= 0.5 ? 1 : 0) === y) correct++;
  }

  const baseRate = posTotal / n;
  const brierUncertainty = baseRate * (1 - baseRate);
  let brierReliability = 0;
  let brierResolution = 0;

  for (const bin of bins) {
    if (bin.count === 0) continue;
    ece += (bin.count / n) * bin.gap;
    if (bin.gap > mce) mce = bin.gap;
    brierReliability += (bin.count / n) * Math.pow(bin.meanPredicted - bin.empiricalFraction, 2);
    brierResolution += (bin.count / n) * Math.pow(bin.empiricalFraction - baseRate, 2);
  }

  return {
    ece,
    mce,
    brierScore: brierSum / n,
    brierReliability,
    brierResolution,
    brierUncertainty,
    logLoss: logLossSum / n,
    rocAuc: computeRocAuc(probs, labels),
    accuracyAt50: correct / n,
  };
}

export function computeProbabilityHistogram(
  probs: number[],
  labels: (0 | 1)[],
  histBins = 20
): { lower: number; upper: number; count: number; posCount: number }[] {
  const out: { lower: number; upper: number; count: number; posCount: number }[] = [];
  for (let b = 0; b < histBins; b++) {
    const lower = b / histBins;
    const upper = (b + 1) / histBins;
    let count = 0;
    let posCount = 0;
    for (let i = 0; i < probs.length; i++) {
      const p = probs[i];
      const inBin = b === histBins - 1 ? p >= lower && p <= upper : p >= lower && p < upper;
      if (inBin) {
        count++;
        posCount += labels[i];
      }
    }
    out.push({ lower, upper, count, posCount });
  }
  return out;
}

export interface ThresholdImpact {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  flaggedCount: number;
  flaggedRate: number;
  actualPositiveAmongFlagged: number; // Empirical precision at threshold
  predictedAvgAmongFlagged: number;
  expectedValueTotal: number;
  expectedValuePerCase: number;
  netBenefit: number; // Vickers & Elkin decision-curve net benefit
}

export function evaluateThresholdDecision(
  probs: number[],
  labels: (0 | 1)[],
  threshold: number,
  interventionCost: number,
  missedPositiveLoss: number,
  interventionBenefit: number
): ThresholdImpact {
  const n = probs.length;
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  let sumFlaggedProb = 0;

  for (let i = 0; i < n; i++) {
    const flagged = probs[i] >= threshold;
    const y = labels[i];
    if (flagged) {
      sumFlaggedProb += probs[i];
      if (y === 1) tp++;
      else fp++;
    } else {
      if (y === 1) fn++;
      else tn++;
    }
  }

  const flaggedCount = tp + fp;
  const expectedValueTotal =
    tp * (interventionBenefit - interventionCost) -
    fp * interventionCost -
    fn * missedPositiveLoss;

  // Classic Vickers & Elkin Net Benefit = TP/N - FP/N * (pt / (1 - pt))
  const oddsWeight = threshold >= 0.99 ? 99 : threshold / Math.max(0.01, 1 - threshold);
  const netBenefit = tp / n - (fp / n) * oddsWeight;

  return {
    tp,
    fp,
    tn,
    fn,
    flaggedCount,
    flaggedRate: flaggedCount / n,
    actualPositiveAmongFlagged: flaggedCount > 0 ? tp / flaggedCount : 0,
    predictedAvgAmongFlagged: flaggedCount > 0 ? sumFlaggedProb / flaggedCount : 0,
    expectedValueTotal,
    expectedValuePerCase: expectedValueTotal / n,
    netBenefit,
  };
}
