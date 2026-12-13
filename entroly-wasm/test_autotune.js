'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { optimize, computeExplorationBonus, profileForQuery, WEIGHT_KEYS } = require('./js/autotune');
const { dreamCycle } = require('./js/evolution_daemon');

const baseline = { w_r: 0.3, w_f: 0.25, w_s: 0.25, w_e: 0.2 };
const positive = { w_r: 0.45, w_f: 0.2, w_s: 0.2, w_e: 0.15 };
const negative = { w_r: 0.15, w_f: 0.3, w_s: 0.3, w_e: 0.25 };
const samples = Array.from({length: 15}, (_, i) => i < 10 ? {w: {...positive}, r: 1} : {w: {...negative}, r: -1});
const before = JSON.stringify(samples);
const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'entroly-pure-autotune-'));
const cwd = process.cwd();
const legacy = path.join(temp, 'feedback_journal.jsonl');
try {
  fs.writeFileSync(legacy, 'synthetic legacy feedback');
  process.chdir(temp);
  const result = optimize(samples, baseline);
  assert(result.optimal.w_r > baseline.w_r);
  assert(Math.abs(WEIGHT_KEYS.reduce((sum, k) => sum + result.blended[k], 0) - 1) < 0.01);
  assert(result.estimatedRegret >= 0);
  assert(computeExplorationBonus(samples).underExplored);
  assert(optimize(samples.slice(0, 4), baseline).confidence <= result.confidence);
  assert.deepEqual(optimize(samples, baseline), result);
  assert.equal(optimize([], baseline), null);
  assert.equal(profileForQuery('fix synthetic bug').confidence, 0);
  assert.deepEqual(profileForQuery('fix synthetic bug', samples), profileForQuery('fix synthetic bug', samples));
  assert.equal(profileForQuery('fix synthetic bug').confidence, 0);
  assert.throws(() => optimize([{w: positive, r: 1, q: 'private'}], baseline), TypeError);
  assert.throws(() => optimize([{w: positive, r: NaN}], baseline), TypeError);
  assert.throws(() => optimize(Array(4097).fill({w: positive, r: 1}), baseline), TypeError);
  assert.equal(dreamCycle(baseline, []).status, 'insufficient_data');
  assert.equal(dreamCycle(baseline, samples).status, 'completed');
  assert.equal(JSON.stringify(samples), before);
  assert.deepEqual(fs.readdirSync(temp), ['feedback_journal.jsonl']);
  assert.equal(fs.readFileSync(legacy, 'utf8'), 'synthetic legacy feedback');
} finally {
  process.chdir(cwd);
  fs.rmSync(temp, {recursive: true, force: true});
}
console.log('Stateless autotune and counterfactual optimization regressions passed');
