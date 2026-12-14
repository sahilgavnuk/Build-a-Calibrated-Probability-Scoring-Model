import { SeededRng, sigmoid } from './prng';
import { DatasetBundle, DatasetId, DatasetRow } from './types';

function stratifiedSplit(
  rows: DatasetRow[],
  trainFrac: number,
  calibFrac: number,
  rng: SeededRng
): { train: DatasetRow[]; calib: DatasetRow[]; test: DatasetRow[] } {
  const positives = rng.shuffle(rows.filter((r) => r.label === 1));
  const negatives = rng.shuffle(rows.filter((r) => r.label === 0));

  const splitClass = (items: DatasetRow[]) => {
    const nTrain = Math.max(1, Math.round(items.length * trainFrac));
    const nCalib = Math.max(1, Math.round(items.length * calibFrac));
    return {
      tr: items.slice(0, nTrain),
      ca: items.slice(nTrain, nTrain + nCalib),
      te: items.slice(nTrain + nCalib),
    };
  };

  const posSplit = splitClass(positives);
  const negSplit = splitClass(negatives);

  return {
    train: rng.shuffle([...posSplit.tr, ...negSplit.tr]),
    calib: rng.shuffle([...posSplit.ca, ...negSplit.ca]),
    test: rng.shuffle([...posSplit.te, ...negSplit.te]),
  };
}

export function generateBenchmarkDataset(
  datasetId: Exclude<DatasetId, 'custom'>,
  sampleSize: number,
  calibFrac: number,
  seed: number
): DatasetBundle {
  const rng = new SeededRng(seed);
  const rows: DatasetRow[] = [];

  if (datasetId === 'healthcare') {
    for (let i = 0; i < sampleSize; i++) {
      // Latent health factors create realistic feature correlation (causing Naive Bayes overconfidence)
      const metabolicFactor = rng.normal(0, 1);
      const vascularFactor = rng.normal(0, 1);

      const age = Math.min(85, Math.max(24, 52 + 12 * vascularFactor + rng.normal(0, 6)));
      const systolicBp = Math.min(200, Math.max(92, 128 + 15 * vascularFactor + 5 * metabolicFactor + rng.normal(0, 8)));
      const ldlHdlRatio = Math.max(1.2, 3.1 + 0.7 * metabolicFactor + 0.25 * vascularFactor + rng.normal(0, 0.45));
      const fastingGlucose = Math.max(68, 102 + 20 * metabolicFactor + rng.normal(0, 10));
      const bmi = Math.min(46, Math.max(17, 26.8 + 3.6 * metabolicFactor + rng.normal(0, 2.2)));
      const stDepression = Math.max(0, 0.85 + 0.55 * vascularFactor + rng.normal(0, 0.5));

      // Non-linear risk score with interaction & threshold effects
      const zAge = (age - 54) / 12;
      const zBp = (systolicBp - 132) / 16;
      const zLipid = (ldlHdlRatio - 3.2) / 0.8;
      const zGlu = (fastingGlucose - 105) / 22;
      const zBmi = (bmi - 27) / 4;
      const zSt = (stDepression - 0.9) / 0.6;

      const interaction =
        0.55 * Math.max(0, zBp) * Math.max(0, zGlu) +
        0.45 * (zSt > 0.6 ? zSt * zSt : 0) -
        0.25 * zBmi * zBmi * 0.2;

      const logOdds =
        -1.35 +
        0.85 * zAge +
        0.92 * zBp +
        0.64 * zLipid +
        0.78 * zGlu +
        0.38 * zBmi +
        0.95 * zSt +
        interaction;

      const trueProb = sigmoid(logOdds);
      const label: 0 | 1 = rng.next() < trueProb ? 1 : 0;
      rows.push({
        id: i + 1,
        features: [age, systolicBp, ldlHdlRatio, fastingGlucose, bmi, stDepression],
        label,
        trueProb,
      });
    }

    const baseRate = rows.reduce((s, r) => s + r.label, 0) / rows.length;
    const split = stratifiedSplit(rows, 0.45, calibFrac, rng);

    return {
      id: 'healthcare',
      name: 'Cardiovascular Risk Screening',
      domain: 'Healthcare',
      targetName: 'Cardiac Event Risk',
      positiveLabel: 'High Risk Positive',
      negativeLabel: 'Low Risk Negative',
      description:
        'Clinical screening cohort combining correlated metabolic and vascular biomarkers with non-linear threshold risk interactions.',
      featureNames: [
        'Age (yrs)',
        'Systolic BP (mmHg)',
        'LDL/HDL Ratio',
        'Fasting Glucose (mg/dL)',
        'BMI (kg/m²)',
        'ECG ST-Depression (mm)',
      ],
      ...split,
      baseRate,
      defaultCosts: {
        interventionCost: 450,
        missedPositiveLoss: 4200,
        interventionBenefit: 3400,
        threshold: 0.3,
      },
    };
  }

  if (datasetId === 'finance') {
    for (let i = 0; i < sampleSize; i++) {
      const anomalyLatent = rng.normal(0, 1);
      const velocityLatent = rng.normal(0, 1);

      const amountZ = rng.normal(0, 1) + 0.65 * anomalyLatent;
      const txVelocity1h = Math.max(0, Math.round(2.4 + 2.1 * velocityLatent + 0.8 * anomalyLatent + rng.normal(0, 1.2)));
      const geoDistanceKm = Math.max(0, Math.exp(2.2 + 1.3 * anomalyLatent + rng.normal(0, 0.9)));
      const deviceRisk = Math.min(1, Math.max(0, sigmoid(-0.6 + 1.1 * anomalyLatent + 0.6 * velocityLatent + rng.normal(0, 0.5))));
      const accountAgeDays = Math.max(1, Math.round(420 - 140 * anomalyLatent + rng.normal(0, 180)));
      const merchantChargeback = Math.min(0.18, Math.max(0.002, 0.024 + 0.018 * anomalyLatent + rng.normal(0, 0.012)));

      const logDist = Math.log1p(geoDistanceKm) - 2.5;
      const newAcctRisk = accountAgeDays < 45 ? 1.45 : accountAgeDays < 120 ? 0.55 : -0.35;
      const interaction =
        0.95 * (txVelocity1h >= 5 && deviceRisk > 0.6 ? 1 : 0) +
        0.65 * Math.max(0, amountZ) * deviceRisk;

      const logOdds =
        -2.25 +
        0.72 * amountZ +
        0.58 * (txVelocity1h - 2.5) +
        0.62 * logDist +
        1.75 * (deviceRisk - 0.35) +
        newAcctRisk +
        0.85 * ((merchantChargeback - 0.025) / 0.018) +
        interaction;

      const trueProb = sigmoid(logOdds);
      const label: 0 | 1 = rng.next() < trueProb ? 1 : 0;
      rows.push({
        id: i + 1,
        features: [amountZ, txVelocity1h, geoDistanceKm, deviceRisk, accountAgeDays, merchantChargeback],
        label,
        trueProb,
      });
    }

    const baseRate = rows.reduce((s, r) => s + r.label, 0) / rows.length;
    const split = stratifiedSplit(rows, 0.45, calibFrac, rng);

    return {
      id: 'finance',
      name: 'Payment Fraud Detection',
      domain: 'Finance',
      targetName: 'Fraudulent Transaction',
      positiveLabel: 'Confirmed Fraud',
      negativeLabel: 'Legitimate Tx',
      description:
        'Card-not-present transaction stream with imbalanced fraud prevalence, velocity bursts, and sharp rule-like device interactions.',
      featureNames: [
        'Amount Z-Score',
        'Tx Velocity (1h)',
        'Geo Distance (km)',
        'Device Risk Index',
        'Account Age (days)',
        'Merchant Chargeback Rate',
      ],
      ...split,
      baseRate,
      defaultCosts: {
        interventionCost: 18,
        missedPositiveLoss: 380,
        interventionBenefit: 350,
        threshold: 0.2,
      },
    };
  }

  // Marketing: SaaS Customer Churn
  for (let i = 0; i < sampleSize; i++) {
    const engagementLatent = rng.normal(0, 1);
    const frictionLatent = rng.normal(0, 1);

    const usageDropPct = Math.min(95, Math.max(-40, 14 - 22 * engagementLatent + 10 * frictionLatent + rng.normal(0, 12)));
    const supportTickets = Math.max(0, Math.round(2.1 + 1.8 * frictionLatent + rng.normal(0, 1.3)));
    const seatUtilization = Math.min(1, Math.max(0.05, 0.62 + 0.18 * engagementLatent - 0.08 * frictionLatent + rng.normal(0, 0.1)));
    const tenureMonths = Math.max(1, Math.round(18 + 10 * engagementLatent + rng.normal(0, 8)));
    const billingRetries = Math.max(0, Math.round(0.45 + 0.65 * frictionLatent + rng.normal(0, 0.55)));
    const npsProxy = Math.min(10, Math.max(0, 6.8 + 1.4 * engagementLatent - 1.1 * frictionLatent + rng.normal(0, 0.9)));

    const cliffInteraction =
      (usageDropPct > 35 && seatUtilization < 0.4 ? 1.15 : 0) +
      (billingRetries >= 2 ? 0.95 : 0);

    const logOdds =
      -1.05 +
      0.88 * ((usageDropPct - 15) / 22) +
      0.62 * (supportTickets - 2) -
      0.95 * ((seatUtilization - 0.6) / 0.2) -
      0.55 * ((tenureMonths - 18) / 10) +
      0.68 * billingRetries -
      0.72 * ((npsProxy - 6.8) / 1.5) +
      cliffInteraction;

    const trueProb = sigmoid(logOdds);
    const label: 0 | 1 = rng.next() < trueProb ? 1 : 0;
    rows.push({
      id: i + 1,
      features: [usageDropPct, supportTickets, seatUtilization, tenureMonths, billingRetries, npsProxy],
      label,
      trueProb,
    });
  }

  const baseRate = rows.reduce((s, r) => s + r.label, 0) / rows.length;
  const split = stratifiedSplit(rows, 0.45, calibFrac, rng);

  return {
    id: 'marketing',
    name: 'SaaS Customer Churn',
    domain: 'Marketing & Retention',
    targetName: '90-Day Churn',
    positiveLabel: 'Churned Account',
    negativeLabel: 'Retained Account',
    description:
      'B2B subscription accounts combining product engagement decay, support friction, and billing failure signals.',
    featureNames: [
      'Usage Drop (%)',
      'Support Tickets (30d)',
      'Seat Utilization',
      'Tenure (months)',
      'Billing Retries',
      'NPS Proxy (0–10)',
    ],
    ...split,
    baseRate,
    defaultCosts: {
      interventionCost: 120,
      missedPositiveLoss: 1450,
      interventionBenefit: 980,
      threshold: 0.35,
    },
  };
}

export function parseCustomCsvDataset(
  csvText: string,
  fileName: string,
  calibFrac: number,
  seed: number
): DatasetBundle {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (lines.length < 60) {
    throw new Error('CSV must contain at least 60 data rows (plus header) for reliable train/calibration/test splitting.');
  }

  const headers = lines[0].split(',').map((h) => h.trim().replace(/^"|"$/g, ''));
  if (headers.length < 3) {
    throw new Error('CSV must include at least 2 numeric feature columns and 1 binary target column.');
  }

  // Locate target column by common name or fallback to last column
  const targetCandidates = ['target', 'label', 'y', 'class', 'outcome', 'churn', 'fraud', 'diagnosis'];
  let targetIdx = headers.findIndex((h) => targetCandidates.includes(h.toLowerCase()));
  if (targetIdx === -1) {
    targetIdx = headers.length - 1;
  }

  const featureIndices: number[] = [];
  const featureNames: string[] = [];
  for (let c = 0; c < headers.length; c++) {
    if (c !== targetIdx) {
      featureIndices.push(c);
      featureNames.push(headers[c] || `Feature ${c + 1}`);
    }
  }

  const rows: DatasetRow[] = [];
  for (let i = 1; i < lines.length; i++) {
    const cells = lines[i].split(',').map((v) => v.trim().replace(/^"|"$/g, ''));
    if (cells.length !== headers.length) continue;

    const rawTarget = cells[targetIdx].toLowerCase();
    let label: 0 | 1 | null = null;
    if (rawTarget === '1' || rawTarget === 'true' || rawTarget === 'yes' || rawTarget === 'positive') {
      label = 1;
    } else if (rawTarget === '0' || rawTarget === 'false' || rawTarget === 'no' || rawTarget === 'negative') {
      label = 0;
    }
    if (label === null) continue;

    const features: number[] = [];
    let valid = true;
    for (const fi of featureIndices) {
      const num = Number(cells[fi]);
      if (!Number.isFinite(num)) {
        valid = false;
        break;
      }
      features.push(num);
    }
    if (valid) {
      rows.push({ id: rows.length + 1, features, label });
    }
  }

  if (rows.length < 50) {
    throw new Error('Parsed fewer than 50 valid numeric rows with binary (0/1) labels.');
  }

  const posCount = rows.filter((r) => r.label === 1).length;
  if (posCount < 8 || rows.length - posCount < 8) {
    throw new Error('Both classes (0 and 1) need at least 8 samples for stratified calibration.');
  }

  const rng = new SeededRng(seed);
  const split = stratifiedSplit(rows, 0.45, calibFrac, rng);
  const baseRate = posCount / rows.length;

  return {
    id: 'custom',
    name: fileName.replace(/\.csv$/i, ''),
    domain: 'Custom CSV',
    targetName: headers[targetIdx],
    positiveLabel: 'Positive (1)',
    negativeLabel: 'Negative (0)',
    description: `User-uploaded binary classification dataset (${rows.length.toLocaleString()} valid rows, ${featureNames.length} numeric features).`,
    featureNames,
    ...split,
    baseRate,
    defaultCosts: {
      interventionCost: 100,
      missedPositiveLoss: 1000,
      interventionBenefit: 750,
      threshold: 0.5,
    },
  };
}
