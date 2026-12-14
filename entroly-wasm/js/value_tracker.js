'use strict';
// Static pricing math and retired runtime tracking compatibility.
const EVOLUTION_TAX_RATE = 0.05;
const PRICING_AS_OF = '2026-10';

// Per-model $/1M tokens — kept in sync with entroly/value_tracker.py (×1000).
const COST_PER_M = {
  default: 3.0,
  'gpt-4o': 2.5, 'gpt-4o-mini': 0.15, 'gpt-4-turbo': 10.0, 'gpt-4': 30.0,
  'gpt-3.5-turbo': 0.5, 'o1': 15.0, 'o1-mini': 3.0, 'o3': 10.0,
  'o3-mini': 1.1, 'o4-mini': 1.1,
  'claude-opus-4': 15.0, 'claude-sonnet-4': 3.0, 'claude-haiku-4': 0.8,
  'claude-opus-4-5': 5.0, 'claude-opus-4-6': 5.0, 'claude-opus-4-7': 5.0,
  'claude-opus-4-8': 5.0, 'claude-haiku-4-5': 1.0,
  'claude-fable-5-1': 10.0, 'claude-opus-5': 5.0, 'claude-opus-5-5': 4.0,
  'claude-sonnet-5': 2.0, 'claude-haiku-5-5': 0.1,
  'claude-3-5-sonnet': 3.0, 'claude-3-5-haiku': 0.8,
  'gemini-2.5-pro': 1.25, 'gemini-2.5-flash': 0.075,
  'gemini-1.5-pro': 1.25, 'gemini-1.5-flash': 0.075,
};

const MODEL_ALIASES = {
  'claude-3-opus': 'claude-opus-4',
  'claude-3-sonnet': 'claude-sonnet-4',
  'claude-3-haiku': 'claude-haiku-4',
  'claude-3.5-sonnet': 'claude-3-5-sonnet',
  'claude-3.5-haiku': 'claude-3-5-haiku',
};

// Bedrock (`anthropic.claude-…`, `us.anthropic.claude-…`) and router
// (`anthropic/claude-…`) names map onto the bare catalog id, as in Python.
function normaliseModel(model) {
  let m = (model || '').toLowerCase();
  for (const marker of ['anthropic.', 'anthropic/']) {
    const cut = m.lastIndexOf(marker);
    if (cut !== -1 && m.slice(cut + marker.length).startsWith('claude-')) {
      m = m.slice(cut + marker.length);
      break;
    }
  }
  return m;
}

function estimateCost(tokens, model = '') {
  let m = normaliseModel(model);
  for (const [alias, canonical] of Object.entries(MODEL_ALIASES)) {
    if (m.startsWith(alias)) { m = canonical + m.slice(alias.length); break; }
  }
  const keys = Object.keys(COST_PER_M).filter(k => k !== 'default')
    .sort((a, b) => b.length - a.length);
  const key = (m && keys.find(k => m.startsWith(k)));
  return (tokens / 1_000_000) * COST_PER_M[key || 'default'];
}

function hasPricedModel(model = '') {
  if (!model) return false;
  let normalized = String(model).toLowerCase();
  for (const [alias, canonical] of Object.entries(MODEL_ALIASES)) {
    if (normalized.startsWith(alias)) {
      normalized = canonical + normalized.slice(alias.length);
      break;
    }
  }
  return Object.keys(COST_PER_M)
    .filter(key => key !== 'default')
    .some(key => normalized.startsWith(key));
}

// ── UTC date keys — MUST match Python time.gmtime()-based keys ──────────

function _pad(n) { return String(n).padStart(2, '0'); }

function _dayKey(d = new Date()) {
  return `${d.getUTCFullYear()}-${_pad(d.getUTCMonth() + 1)}-${_pad(d.getUTCDate())}`;
}

function _monthKey(d = new Date()) {
  return `${d.getUTCFullYear()}-${_pad(d.getUTCMonth() + 1)}`;
}

function _weekKey(d = new Date()) {
  // ISO-8601 week, matching Python datetime.date.isocalendar().
  const t = new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate()));
  const day = t.getUTCDay() || 7;          // Mon=1..Sun=7
  t.setUTCDate(t.getUTCDate() + 4 - day);  // nearest Thursday
  const isoYear = t.getUTCFullYear();
  const yearStart = new Date(Date.UTC(isoYear, 0, 1));
  const week = Math.ceil((((t - yearStart) / 86400000) + 1) / 7);
  return `${isoYear}-W${_pad(week)}`;
}

class ValueTracker {
  constructor() { Object.freeze(this); }
  record() {}
  recordEvent() {}
  recordHallucinationBlocked() {}
  recordRoutingSaving() {}
  getActivity() { return []; }
  getTrends() {
    return { status: 'removed', measurement_available: false,
             lifetime: {}, daily: [], weekly: [], monthly: [], activity: [] };
  }
  getValueReceipt() {
    return { schema_version: 'entroly.value-receipt.v1', status: 'removed',
             measurement_available: false, reason: 'Runtime value tracking has been removed',
             pricing: { source: 'bundled', as_of: PRICING_AS_OF } };
  }
  getEvolutionBudget() {
    return { status: 'removed', availableUsd: 0, totalEarnedUsd: 0,
             totalSpentUsd: 0, canEvolve: false, taxRate: EVOLUTION_TAX_RATE };
  }
  recordEvolutionSpend() { return { status: 'rejected', remainingUsd: 0 }; }
  stats() { return { ...this.getTrends(), budget: this.getEvolutionBudget() }; }
}
function getTracker() { return new ValueTracker(); }
module.exports = { ValueTracker, EVOLUTION_TAX_RATE, estimateCost, getTracker };
