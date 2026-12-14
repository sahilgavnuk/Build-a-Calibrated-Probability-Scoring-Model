import { clipProb, SeededRng, sigmoid } from './prng';
import { DatasetRow } from './types';

export interface TrainedClassifier {
  predictProba: (rows: DatasetRow[]) => number[];
}

interface Scaler {
  means: number[];
  stds: number[];
}

function fitScaler(rows: DatasetRow[]): Scaler {
  const n = rows.length;
  const d = rows[0].features.length;
  const means = new Array<number>(d).fill(0);
  const stds = new Array<number>(d).fill(1);

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      means[j] += rows[i].features[j];
    }
  }
  for (let j = 0; j < d; j++) means[j] /= n;

  const vars = new Array<number>(d).fill(0);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      const diff = rows[i].features[j] - means[j];
      vars[j] += diff * diff;
    }
  }
  for (let j = 0; j < d; j++) {
    stds[j] = Math.sqrt(vars[j] / n) || 1;
  }

  return { means, stds };
}

function transformWithScaler(row: DatasetRow, scaler: Scaler): number[] {
  const out = new Array<number>(row.features.length);
  for (let j = 0; j < row.features.length; j++) {
    out[j] = (row.features[j] - scaler.means[j]) / scaler.stds[j];
  }
  return out;
}

/**
 * L2-regularized Logistic Regression trained with momentum gradient descent.
 */
export function trainLogisticRegression(
  trainRows: DatasetRow[],
  l2Lambda = 0.05
): TrainedClassifier {
  const scaler = fitScaler(trainRows);
  const n = trainRows.length;
  const d = trainRows[0].features.length;
  const X = trainRows.map((r) => transformWithScaler(r, scaler));
  const y = trainRows.map((r) => r.label);

  const weights = new Array<number>(d).fill(0);
  let bias = 0;

  const vW = new Array<number>(d).fill(0);
  let vB = 0;
  const lr = 0.25;
  const momentum = 0.85;
  const epochs = 260;

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW = new Array<number>(d).fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      let z = bias;
      const xi = X[i];
      for (let j = 0; j < d; j++) {
        z += weights[j] * xi[j];
      }
      const p = sigmoid(z);
      const err = p - y[i];
      gradB += err;
      for (let j = 0; j < d; j++) {
        gradW[j] += err * xi[j];
      }
    }

    const stepLr = lr * (0.5 * (1 + Math.cos((Math.PI * epoch) / epochs)));
    gradB /= n;
    vB = momentum * vB + stepLr * gradB;
    bias -= vB;

    for (let j = 0; j < d; j++) {
      const g = gradW[j] / n + l2Lambda * weights[j];
      vW[j] = momentum * vW[j] + stepLr * g;
      weights[j] -= vW[j];
    }
  }

  return {
    predictProba: (rows: DatasetRow[]) =>
      rows.map((r) => {
        const x = transformWithScaler(r, scaler);
        let z = bias;
        for (let j = 0; j < d; j++) z += weights[j] * x[j];
        return clipProb(sigmoid(z), 1e-5);
      }),
  };
}

/**
 * CART Decision Tree Node for Random Forest.
 */
type TreeNode =
  | { isLeaf: true; prob: number }
  | { isLeaf: false; featureIdx: number; threshold: number; left: TreeNode; right: TreeNode };

function buildDecisionTree(
  rows: DatasetRow[],
  maxDepth: number,
  minSamplesLeaf: number,
  maxFeatures: number,
  rng: SeededRng,
  depth = 0
): TreeNode {
  const n = rows.length;
  let posCount = 0;
  for (let i = 0; i < n; i++) posCount += rows[i].label;

  // Laplace-smoothed leaf probability
  const leafProb = (posCount + 0.5) / (n + 1);

  if (depth >= maxDepth || posCount === 0 || posCount === n || n < minSamplesLeaf * 2) {
    return { isLeaf: true, prob: leafProb };
  }

  const d = rows[0].features.length;
  const allFeatures = Array.from({ length: d }, (_, idx) => idx);
  const candidateFeatures = rng.shuffle(allFeatures).slice(0, maxFeatures);

  const pParent = posCount / n;
  const parentGini = 2 * pParent * (1 - pParent);

  let bestGain = 1e-7;
  let bestFeature = -1;
  let bestThreshold = 0;

  for (const fIdx of candidateFeatures) {
    // Sort indices by feature value
    const sorted = rows
      .map((r) => ({ val: r.features[fIdx], y: r.label }))
      .sort((a, b) => a.val - b.val);

    let leftPos = 0;
    let leftCount = 0;

    for (let i = 0; i < n - 1; i++) {
      leftCount++;
      leftPos += sorted[i].y;

      // Only split between distinct feature values
      if (sorted[i].val === sorted[i + 1].val) continue;
      if (leftCount < minSamplesLeaf || n - leftCount < minSamplesLeaf) continue;

      const rightCount = n - leftCount;
      const rightPos = posCount - leftPos;

      const pL = leftPos / leftCount;
      const pR = rightPos / rightCount;
      const giniL = 2 * pL * (1 - pL);
      const giniR = 2 * pR * (1 - pR);

      const weightedGini = (leftCount / n) * giniL + (rightCount / n) * giniR;
      const gain = parentGini - weightedGini;

      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = fIdx;
        bestThreshold = 0.5 * (sorted[i].val + sorted[i + 1].val);
      }
    }
  }

  if (bestFeature === -1) {
    return { isLeaf: true, prob: leafProb };
  }

  const leftRows: DatasetRow[] = [];
  const rightRows: DatasetRow[] = [];
  for (let i = 0; i < n; i++) {
    if (rows[i].features[bestFeature] <= bestThreshold) {
      leftRows.push(rows[i]);
    } else {
      rightRows.push(rows[i]);
    }
  }

  if (leftRows.length === 0 || rightRows.length === 0) {
    return { isLeaf: true, prob: leafProb };
  }

  return {
    isLeaf: false,
    featureIdx: bestFeature,
    threshold: bestThreshold,
    left: buildDecisionTree(leftRows, maxDepth, minSamplesLeaf, maxFeatures, rng, depth + 1),
    right: buildDecisionTree(rightRows, maxDepth, minSamplesLeaf, maxFeatures, rng, depth + 1),
  };
}

function predictTree(node: TreeNode, features: number[]): number {
  let curr = node;
  while (!curr.isLeaf) {
    curr = features[curr.featureIdx] <= curr.threshold ? curr.left : curr.right;
  }
  return curr.prob;
}

/**
 * Bootstrap-aggregated Random Forest classifier.
 * Naturally exhibits under-confident probability compression away from 0 and 1.
 */
export function trainRandomForest(
  trainRows: DatasetRow[],
  nTrees = 35,
  maxDepth = 5,
  seed = 101
): TrainedClassifier {
  const rng = new SeededRng(seed);
  const n = trainRows.length;
  const d = trainRows[0].features.length;
  const maxFeatures = Math.max(2, Math.round(Math.sqrt(d)));
  const minSamplesLeaf = Math.max(4, Math.floor(n * 0.012));

  const trees: TreeNode[] = [];
  for (let t = 0; t < nTrees; t++) {
    const bootstrap: DatasetRow[] = new Array(n);
    for (let i = 0; i < n; i++) {
      bootstrap[i] = trainRows[rng.int(0, n)];
    }
    trees.push(buildDecisionTree(bootstrap, maxDepth, minSamplesLeaf, maxFeatures, rng));
  }

  return {
    predictProba: (rows: DatasetRow[]) =>
      rows.map((r) => {
        let sum = 0;
        for (let t = 0; t < trees.length; t++) {
          sum += predictTree(trees[t], r.features);
        }
        return clipProb(sum / trees.length, 1e-5);
      }),
  };
}

/**
 * Gaussian Naive Bayes classifier.
 * Because features have latent correlation, conditional independence assumptions
 * produce classic overconfident S-curve probability distortion near 0 and 1.
 */
export function trainGaussianNaiveBayes(trainRows: DatasetRow[]): TrainedClassifier {
  const d = trainRows[0].features.length;
  const posRows = trainRows.filter((r) => r.label === 1);
  const negRows = trainRows.filter((r) => r.label === 0);

  const priorPos = posRows.length / trainRows.length;
  const priorNeg = negRows.length / trainRows.length;

  const computeStats = (subset: DatasetRow[]) => {
    const means = new Array<number>(d).fill(0);
    const vars = new Array<number>(d).fill(0);
    for (const r of subset) {
      for (let j = 0; j < d; j++) means[j] += r.features[j];
    }
    for (let j = 0; j < d; j++) means[j] /= subset.length;
    for (const r of subset) {
      for (let j = 0; j < d; j++) {
        const diff = r.features[j] - means[j];
        vars[j] += diff * diff;
      }
    }
    for (let j = 0; j < d; j++) {
      vars[j] = Math.max(1e-6, vars[j] / subset.length);
    }
    return { means, vars };
  };

  const posStats = computeStats(posRows);
  const negStats = computeStats(negRows);

  const logLikelihood = (x: number[], stats: { means: number[]; vars: number[] }) => {
    let ll = 0;
    for (let j = 0; j < d; j++) {
      const v = stats.vars[j];
      const diff = x[j] - stats.means[j];
      ll += -0.5 * (Math.log(2 * Math.PI * v) + (diff * diff) / v);
    }
    return ll;
  };

  return {
    predictProba: (rows: DatasetRow[]) =>
      rows.map((r) => {
        const logP1 = Math.log(Math.max(1e-6, priorPos)) + logLikelihood(r.features, posStats);
        const logP0 = Math.log(Math.max(1e-6, priorNeg)) + logLikelihood(r.features, negStats);
        // Log-sum-exp posterior
        const maxLog = Math.max(logP1, logP0);
        const e1 = Math.exp(logP1 - maxLog);
        const e0 = Math.exp(logP0 - maxLog);
        return clipProb(e1 / (e1 + e0), 1e-5);
      }),
  };
}
