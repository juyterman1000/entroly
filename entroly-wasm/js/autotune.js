// Stateless reward-weighted optimization for explicit, ordered numeric samples.
// No journal, config writes, background timers or automatic feedback capture.
// ── Constants ──
const WEIGHT_KEYS = ['w_r', 'w_f', 'w_s', 'w_e'];
const DEFAULTS = { w_r: 0.30, w_f: 0.25, w_s: 0.25, w_e: 0.20, exploration: 0.1 };
const DECAY_GAMMA = 0.995;       // Per-episode decay (half-life ≈ 138 episodes)
const WARMUP_EPISODES = 8;       // Min episodes before tuning
const MAX_BLEND_RATE = 0.5;      // Max single-step movement toward optimal
const EXPLORATION_C = 0.1;       // UCB exploration constant
const MIN_WEIGHT = 0.05;         // Floor per weight
const MAX_WEIGHT = 0.80;         // Ceiling per weight
const MAX_SAMPLES = 4096;

// Numeric-only inputs. The caller provides samples in chronological order;
// timestamps, prompts, source paths and identifiers are unnecessary.
function validateWeights(weights) {
  if (!weights || typeof weights !== 'object' ||
      Object.keys(weights).length !== WEIGHT_KEYS.length ||
      WEIGHT_KEYS.some(k => !Object.hasOwn(weights, k) ||
        typeof weights[k] !== 'number' || !Number.isFinite(weights[k]) ||
        weights[k] < 0 || weights[k] > 1) ||
      WEIGHT_KEYS.reduce((sum, k) => sum + weights[k], 0) <= 0) {
    throw new TypeError('Expected four finite nonnegative weights');
  }
  return Object.fromEntries(WEIGHT_KEYS.map(k => [k, weights[k]]));
}

function validateSamples(samples) {
  if (!Array.isArray(samples) || samples.length > MAX_SAMPLES) {
    throw new TypeError('Expected a bounded sample array');
  }
  return samples.map(sample => {
    if (!sample || typeof sample !== 'object' ||
        Object.keys(sample).length !== 2 ||
        !Object.hasOwn(sample, 'w') || !Object.hasOwn(sample, 'r') ||
        typeof sample.r !== 'number' || !Number.isFinite(sample.r) ||
        sample.r < -1 || sample.r > 1) {
      throw new TypeError('Expected numeric weight and reward samples only');
    }
    return { w: validateWeights(sample.w), r: sample.r };
  });
}

// --- Reward-Weighted Optimizer ---

/**
 * Extract weight vector from an episode's stored format.
 */
function extractWeights(w) {
  return {
    w_r: w.w_r ?? w.R ?? DEFAULTS.w_r,
    w_f: w.w_f ?? w.F ?? DEFAULTS.w_f,
    w_s: w.w_s ?? w.S ?? DEFAULTS.w_s,
    w_e: w.w_e ?? w.E ?? DEFAULTS.w_e,
  };
}

/**
 * Normalize weight vector to sum=1, clamped to [MIN_WEIGHT, MAX_WEIGHT].
 */
function normalizeWeights(w) {
  const out = {};
  for (const k of WEIGHT_KEYS) out[k] = Math.max(MIN_WEIGHT, Math.min(MAX_WEIGHT, w[k]));
  const sum = WEIGHT_KEYS.reduce((s, k) => s + out[k], 0);
  for (const k of WEIGHT_KEYS) out[k] = Math.round(out[k] / sum * 10000) / 10000;
  return out;
}

/**
 * Core optimizer: reward-weighted regression with all research enhancements.
 *
 * @param {object[]} samples - Explicit ordered numeric weight and reward samples
 * @param {object} currentWeights - Current weight vector {w_r, w_f, w_s, w_e}
 * @returns {object|null} Optimization result
 */
function optimize(samples, currentWeights) {
  const episodes = validateSamples(samples);
  currentWeights = validateWeights(currentWeights);
  if (episodes.length < 3) return null;

  // Advantage normalization
  const rewards = episodes.map(e => e.r);
  const μ = rewards.reduce((a, b) => a + b) / rewards.length;
  const σ = Math.sqrt(rewards.reduce((s, r) => s + (r - μ) ** 2, 0) / rewards.length);

  // Edge case: when all rewards are identical (σ≈0), advantage normalization
  // produces all-zero advantages. Fall back to raw reward weighting with decay.
  const useRawRewards = σ < 1e-6;
  const advantages = useRawRewards
    ? rewards.map(r => r > 0 ? 1.0 : r < 0 ? -1.0 : 0)
    : rewards.map(r => (r - μ) / (σ + 1e-8));

  // Exponential decay — newer episodes matter more
  const sortedEps = episodes;
  const decayWeights = sortedEps.map((e, i) => DECAY_GAMMA ** (episodes.length - 1 - i));

  // Reward-weighted mean: positive advantages attract, negative repel
  const attract = { w_r: 0, w_f: 0, w_s: 0, w_e: 0 };
  let attractSum = 0;
  const repel = { w_r: 0, w_f: 0, w_s: 0, w_e: 0 };
  let repelSum = 0;

  for (let i = 0; i < sortedEps.length; i++) {
    const ep = sortedEps[i];
    const w = extractWeights(ep.w);
    const adv = advantages[i];
    const decay = decayWeights[i];

    if (adv > 0) {
      const weight = decay * adv;
      for (const k of WEIGHT_KEYS) attract[k] += weight * w[k];
      attractSum += weight;
    } else if (adv < 0) {
      const weight = decay * Math.abs(adv);
      for (const k of WEIGHT_KEYS) repel[k] += weight * w[k];
      repelSum += weight;
    }
  }

  // Normalize. If no positive signal at all, return null.
  if (attractSum > 0) for (const k of WEIGHT_KEYS) attract[k] /= attractSum;
  else return null;

  if (repelSum > 0) for (const k of WEIGHT_KEYS) repel[k] /= repelSum;

  // Per-dimension step size: high SNR → larger step
  const dimStats = {};
  for (const k of WEIGHT_KEYS) {
    const values = sortedEps.map(e => extractWeights(e.w)[k]);
    const mean = values.reduce((a, b) => a + b) / values.length;
    const std = Math.sqrt(values.reduce((s, v) => s + (v - mean) ** 2, 0) / values.length) || 0.01;
    const snr = Math.abs(attract[k] - currentWeights[k]) / std;
    dimStats[k] = { mean, std, snr };
  }

  // Compute per-dimension blend rate: α_k = base_α · sigmoid(SNR_k)
  const N = episodes.length;
  const confidence = Math.min(1.0, N / WARMUP_EPISODES);
  const baseAlpha = confidence * MAX_BLEND_RATE;

  // Natural gradient update with attraction/repulsion
  const β = repelSum > 0 ? 0.15 * Math.min(1.0, repelSum / attractSum) : 0;
  const optimal = {};
  const blended = {};

  for (const k of WEIGHT_KEYS) {
    // Raw optimal direction
    const attractDelta = attract[k] - currentWeights[k];
    const repelDelta = repelSum > 0 ? (repel[k] - currentWeights[k]) : 0;
    const natGradScale = 1.0 / (dimStats[k].std ** 2 + 0.01); // Inverse Fisher (diagonal)
    const sigmoidSNR = 1.0 / (1.0 + Math.exp(-2 * (dimStats[k].snr - 0.5))); // sigmoid centering

    // Per-dimension adaptive alpha
    const αk = baseAlpha * sigmoidSNR;

    // Optimal = attraction - β·repulsion
    optimal[k] = attract[k] - β * repelDelta;

    // Blended = current + αk · natGrad · direction
    const direction = (optimal[k] - currentWeights[k]) * natGradScale;
    const clampedDirection = Math.max(-0.1, Math.min(0.1, direction)); // Prevent wild jumps
    blended[k] = currentWeights[k] + αk * clampedDirection;
  }

  const normalizedOptimal = normalizeWeights(optimal);
  const normalizedBlended = normalizeWeights(blended);

  // Exploration bonus
  const exploration = computeExplorationBonus(sortedEps);

  // Polyak average
  const polyak = { w_r: 0, w_f: 0, w_s: 0, w_e: 0 };
  for (const ep of sortedEps) {
    const w = extractWeights(ep.w);
    for (const k of WEIGHT_KEYS) polyak[k] += w[k];
  }
  for (const k of WEIGHT_KEYS) polyak[k] /= sortedEps.length;
  const normalizedPolyak = normalizeWeights(polyak);

  // Regret estimation
  const avgObserved = μ;
  const avgPositive = episodes.filter(e => e.r > 0).length > 0
    ? episodes.filter(e => e.r > 0).reduce((s, e) => s + e.r, 0) / episodes.filter(e => e.r > 0).length
    : 0;
  const estimatedRegret = Math.max(0, (avgPositive - avgObserved) * N);

  return {
    optimal: normalizedOptimal,
    blended: normalizedBlended,
    polyak: normalizedPolyak,
    confidence,
    baseAlpha,
    perDimStats: dimStats,
    exploration,
    successCount: episodes.filter(e => e.r > 0).length,
    failureCount: episodes.filter(e => e.r < 0).length,
    neutralCount: episodes.filter(e => e.r === 0).length,
    totalEpisodes: N,
    estimatedRegret: Math.round(estimatedRegret * 100) / 100,
    advantageMean: Math.round(μ * 1000) / 1000,
    advantageStd: Math.round(σ * 1000) / 1000,
    decayEffectiveN: Math.round(decayWeights.reduce((a, b) => a + b) * 10) / 10,
  };
}


/**
 * UCB1-style exploration bonus.
 * Identifies which weight dimension is most under-explored.
 */
function computeExplorationBonus(samples) {
  const episodes = validateSamples(samples);
  if (episodes.length < 5) return null;

  const stats = {};
  for (const k of WEIGHT_KEYS) {
    const values = episodes.map(e => extractWeights(e.w)[k]);
    const mean = values.reduce((a, b) => a + b) / values.length;
    const variance = values.reduce((s, v) => s + (v - mean) ** 2, 0) / values.length;
    const std = Math.sqrt(variance);
    const cv = std / Math.max(mean, 0.01); // coefficient of variation

    // UCB bonus: how uncertain are we about this dimension?
    const ucbBonus = EXPLORATION_C * Math.sqrt(Math.log(episodes.length) / Math.max(values.length, 1));
    stats[k] = { mean: Math.round(mean * 1000) / 1000, std: Math.round(std * 1000) / 1000, cv: Math.round(cv * 1000) / 1000, ucbBonus: Math.round(ucbBonus * 1000) / 1000 };
  }

  // Most under-explored = highest CV
  let maxCv = 0, underExplored = null;
  for (const k of WEIGHT_KEYS) {
    if (stats[k].cv > maxCv) { maxCv = stats[k].cv; underExplored = k; }
  }

  return { perDim: stats, underExplored, suggestion: `Try varying ${underExplored} more` };
}


// --- Task-Conditioned Weight Profiles ---
// Different tasks need different weights: debugging prioritizes recency+semantic,
// feature work prioritizes entropy+frequency. Profiles are optimized independently.

// Simple task classifier (mirrors the Rust classify_task logic)
const TASK_PATTERNS = {
  Debugging:    /\b(fix|bug|error|crash|issue|debug|broken|fail|wrong|exception|undefined|null|stack|trace)\b/i,
  Feature:      /\b(add|implement|create|build|feature|new|support|integrate|enable)\b/i,
  Refactoring:  /\b(refactor|clean|reorganize|simplify|extract|rename|move|split|merge|dedup)\b/i,
  Performance:  /\b(optimize|performance|slow|fast|speed|cache|memory|leak|bottleneck|latency)\b/i,
  Testing:      /\b(test|spec|assert|expect|mock|stub|coverage|unit|integration|e2e)\b/i,
  Documentation:/\b(document|readme|comment|explain|describe|usage|api|jsdoc|typedoc)\b/i,
};

function classifyQuery(query) {
  if (!query) return 'General';
  for (const [type, pattern] of Object.entries(TASK_PATTERNS)) {
    if (pattern.test(query)) return type;
  }
  return 'General';
}

// Default weight priors per task type (informed by domain knowledge)
const TASK_PRIORS = {
  Debugging:     { w_r: 0.35, w_f: 0.15, w_s: 0.35, w_e: 0.15 },
  Feature:       { w_r: 0.20, w_f: 0.25, w_s: 0.25, w_e: 0.30 },
  Refactoring:   { w_r: 0.15, w_f: 0.35, w_s: 0.20, w_e: 0.30 },
  Performance:   { w_r: 0.25, w_f: 0.30, w_s: 0.25, w_e: 0.20 },
  Testing:       { w_r: 0.30, w_f: 0.20, w_s: 0.30, w_e: 0.20 },
  Documentation: { w_r: 0.20, w_f: 0.20, w_s: 0.30, w_e: 0.30 },
  General:       { w_r: DEFAULTS.w_r, w_f: DEFAULTS.w_f, w_s: DEFAULTS.w_s, w_e: DEFAULTS.w_e },
};

// Fixed priors and optional explicit numeric samples are computed on demand.
// No query or learned profile is saved between calls.
function profileForQuery(query, samples = []) {
  const taskType = classifyQuery(query);
  const weights = { ...TASK_PRIORS[taskType] };
  const result = optimize(samples, weights);
  return { weights: result ? result.blended : weights, taskType,
           confidence: result ? result.confidence : 0 };
}

function applyTaskProfile(engine, query) {
  const profile = profileForQuery(query);
  const w = profile.weights;
  engine.set_weights(w.w_r, w.w_f, w.w_s, w.w_e);
  return profile;
}

module.exports = {
  optimize, computeExplorationBonus, profileForQuery, applyTaskProfile,
  classifyQuery, validateWeights, validateSamples, extractWeights,
  normalizeWeights, WEIGHT_KEYS: Object.freeze([...WEIGHT_KEYS]),
  DEFAULTS: Object.freeze({ ...DEFAULTS }),
  TASK_PRIORS: Object.freeze(Object.fromEntries(Object.entries(TASK_PRIORS)
    .map(([key, value]) => [key, Object.freeze({ ...value })]))),
};
