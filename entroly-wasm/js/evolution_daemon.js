/** Stateless reward-weighted counterfactual search over caller-supplied samples. */
'use strict';
const { WEIGHT_KEYS, validateWeights, validateSamples } = require('./autotune');
const DREAM_PERTURBATION = 0.08;
const DREAM_MAX_TRIALS = 5;

function scoreWeights(weights, episodes) {
  let total = 0;
  for (const ep of episodes) {
    let dot = 0, normA = 0, normB = 0;
    for (const k of WEIGHT_KEYS) {
      const a = weights[k], b = ep.w[k];
      dot += a * b; normA += a * a; normB += b * b;
    }
    total += ep.r * dot / (Math.sqrt(normA * normB) + 1e-8);
  }
  return episodes.length ? total / episodes.length : 0;
}

// No idle timer, session ownership, file access, history or automatic learning.
function dreamCycle(currentWeights, samples) {
  const current = validateWeights(currentWeights);
  const episodes = validateSamples(samples);
  if (episodes.length < 5) return { status: 'insufficient_data', improvements: 0, bestScore: 0 };
  let bestWeights = current, bestScore = scoreWeights(current, episodes), improvements = 0;
  for (let trial = 0; trial < DREAM_MAX_TRIALS; trial++) {
    const candidate = {};
    for (const k of WEIGHT_KEYS) {
      const noise = (Math.random() + Math.random() + Math.random() - 1.5) * DREAM_PERTURBATION;
      candidate[k] = Math.max(0.05, Math.min(0.80, bestWeights[k] + noise));
    }
    const sum = WEIGHT_KEYS.reduce((acc, k) => acc + candidate[k], 0);
    for (const k of WEIGHT_KEYS) candidate[k] = Math.round(candidate[k] / sum * 10000) / 10000;
    const score = scoreWeights(candidate, episodes);
    if (score > bestScore) { bestScore = score; bestWeights = candidate; improvements++; }
  }
  return { status: 'completed', improvements, bestScore: Math.round(bestScore * 1000) / 1000,
           bestWeights, trials: DREAM_MAX_TRIALS };
}

module.exports = { dreamCycle };
