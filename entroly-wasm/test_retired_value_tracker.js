'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { ValueTracker, estimateCost, getTracker } = require('./js/value_tracker');
const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'entroly-retired-value-'));
try {
  const legacy = path.join(dir, 'value_tracker.json');
  fs.writeFileSync(legacy, '{"synthetic":"historical"}');
  const tracker = new ValueTracker(dir);
  tracker.record({tokensSaved: 123, model: 'synthetic'});
  tracker.recordEvent('synthetic', 'not retained');
  assert.equal(tracker.getValueReceipt().measurement_available, false);
  assert.deepEqual(tracker.getActivity(), []);
  assert.equal(tracker.getEvolutionBudget().canEvolve, false);
  assert.equal(tracker.recordEvolutionSpend(1).status, 'rejected');
  assert.equal(estimateCost(1000, 'gpt-4o'), 0.0025);
  assert.notEqual(getTracker(), getTracker());
  assert.deepEqual(fs.readdirSync(dir), ['value_tracker.json']);
  assert.equal(fs.readFileSync(legacy, 'utf8'), '{"synthetic":"historical"}');
} finally { fs.rmSync(dir, {recursive: true, force: true}); }
console.log('Retired value tracker has no retained state');
