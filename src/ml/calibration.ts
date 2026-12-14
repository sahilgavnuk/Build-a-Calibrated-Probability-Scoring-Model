import { clipProb, logit } from './prng';

export interface Calibrator {
  calibrate: (rawProbs: number[]) => number[];
  paramsSummary: string;
}

/**
 * Platt Scaling (Logistic Sigmoid Calibration) via Lin, Lin & Weng (2007)
 * Newton-Raphson algorithm with backtracking line search on logits z = logit(p).
 */
export function fitPlattScaling(calibProbs: number[], calibLabels: (0 | 1)[]): Calibrator {
  const n = calibProbs.length;
  const z = calibProbs.map((p) => logit(p));

  let nPos = 0;
  for (let i = 0; i < n; i++) nPos += calibLabels[i];
  const nNeg = n - nPos;

  const hiTarget = (nPos + 1) / (nPos + 2);
  const loTarget = 1 / (nNeg + 2);
  const t = calibLabels.map((y) => (y === 1 ? hiTarget : loTarget));

  let A = 0;
  let B = Math.log((nNeg + 1) / (nPos + 1));

  const maxIter = 100;
  const minStep = 1e-10;
  const sigma = 1e-12;

  const evalLoss = (a: number, b: number) => {
    let fval = 0;
    for (let i = 0; i < n; i++) {
      const fApB = a * z[i] + b;
      if (fApB >= 0) {
        fval += t[i] * fApB + Math.log1p(Math.exp(-fApB));
      } else {
        fval += (t[i] - 1) * fApB + Math.log1p(Math.exp(fApB));
      }
    }
    return fval;
  };

  let fval = evalLoss(A, B);

  for (let iter = 0; iter < maxIter; iter++) {
    let h11 = sigma;
    let h22 = sigma;
    let h21 = 0;
    let g1 = 0;
    let g2 = 0;

    for (let i = 0; i < n; i++) {
      const fApB = A * z[i] + B;
      let p: number;
      let q: number;
      if (fApB >= 0) {
        const expNeg = Math.exp(-fApB);
        p = expNeg / (1 + expNeg);
        q = 1 / (1 + expNeg);
      } else {
        const expPos = Math.exp(fApB);
        p = 1 / (1 + expPos);
        q = expPos / (1 + expPos);
      }
      const d2 = p * q;
      h11 += z[i] * z[i] * d2;
      h22 += d2;
      h21 += z[i] * d2;
      const d1 = t[i] - p;
      g1 += z[i] * d1;
      g2 += d1;
    }

    if (Math.abs(g1) < 1e-5 && Math.abs(g2) < 1e-5) {
      break;
    }

    const det = h11 * h22 - h21 * h21;
    if (Math.abs(det) < 1e-15) break;

    const dA = -(h22 * g1 - h21 * g2) / det;
    const dB = -(-h21 * g1 + h11 * g2) / det;
    const gd = g1 * dA + g2 * dB;

    let stepsize = 1;
    while (stepsize >= minStep) {
      const newA = A + stepsize * dA;
      const newB = B + stepsize * dB;
      const newf = evalLoss(newA, newB);
      if (newf < fval + 1e-4 * stepsize * gd) {
        A = newA;
        B = newB;
        fval = newf;
        break;
      }
      stepsize /= 2;
    }
    if (stepsize < minStep) break;
  }

  const predictSingle = (rawP: number) => {
    const zi = logit(rawP);
    const fApB = A * zi + B;
    const cal = fApB >= 0 ? Math.exp(-fApB) / (1 + Math.exp(-fApB)) : 1 / (1 + Math.exp(fApB));
    return clipProb(cal, 1e-5);
  };

  return {
    calibrate: (rawProbs: number[]) => rawProbs.map(predictSingle),
    paramsSummary: `Sigmoid slope A = ${(-A).toFixed(3)}, intercept B = ${(-B).toFixed(3)}`,
  };
}

interface IsoBlock {
  minX: number;
  maxX: number;
  sumY: number;
  weight: number;
}

/**
 * Non-parametric Isotonic Regression using the exact
 * Pool Adjacent Violators Algorithm (PAVA) with piecewise-linear interpolation.
 */
export function fitIsotonicRegression(calibProbs: number[], calibLabels: (0 | 1)[]): Calibrator {
  const pairs = calibProbs
    .map((p, idx) => ({ x: p, y: calibLabels[idx] as number }))
    .sort((a, b) => a.x - b.x);

  // Aggregate exact ties first so PAVA is well-defined
  const blocks: IsoBlock[] = [];
  for (const pt of pairs) {
    const last = blocks[blocks.length - 1];
    if (last && Math.abs(last.maxX - pt.x) < 1e-12) {
      last.sumY += pt.y;
      last.weight += 1;
    } else {
      blocks.push({ minX: pt.x, maxX: pt.x, sumY: pt.y, weight: 1 });
    }
  }

  // Pool Adjacent Violators Algorithm (PAVA)
  const stack: IsoBlock[] = [];
  for (const b of blocks) {
    stack.push({ ...b });
    while (stack.length >= 2) {
      const top = stack[stack.length - 1];
      const prev = stack[stack.length - 2];
      const prevMean = prev.sumY / prev.weight;
      const topMean = top.sumY / top.weight;
      if (prevMean > topMean) {
        prev.sumY += top.sumY;
        prev.weight += top.weight;
        prev.maxX = top.maxX;
        stack.pop();
      } else {
        break;
      }
    }
  }

  // Build sorted piecewise-linear knots from flat PAVA blocks
  const knots: { x: number; y: number }[] = [];
  for (const blk of stack) {
    const val = clipProb(blk.sumY / blk.weight, 1e-4);
    knots.push({ x: blk.minX, y: val });
    if (blk.maxX > blk.minX) {
      knots.push({ x: blk.maxX, y: val });
    }
  }

  const predictSingle = (rawP: number) => {
    if (knots.length === 0) return clipProb(rawP, 1e-4);
    if (rawP <= knots[0].x) return knots[0].y;
    const last = knots[knots.length - 1];
    if (rawP >= last.x) return last.y;

    // Binary search for enclosing interval
    let lo = 0;
    let hi = knots.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (knots[mid].x <= rawP) lo = mid;
      else hi = mid;
    }

    const k0 = knots[lo];
    const k1 = knots[hi];
    if (Math.abs(k1.x - k0.x) < 1e-12) return k0.y;
    const frac = (rawP - k0.x) / (k1.x - k0.x);
    return clipProb(k0.y + frac * (k1.y - k0.y), 1e-4);
  };

  return {
    calibrate: (rawProbs: number[]) => rawProbs.map(predictSingle),
    paramsSummary: `${stack.length} monotonic PAVA plateaus across [${knots[0]?.x.toFixed(2) ?? '0.00'}, ${knots[knots.length - 1]?.x.toFixed(2) ?? '1.00'}]`,
  };
}
