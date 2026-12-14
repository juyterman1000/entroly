'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { VaultManager } = require('./js/vault');
const { VaultObserver } = require('./js/vault_observer');
const { WorkGraphStore, WorkGraphStoreError } = require('./js/work_graph_store');
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'entroly-retired-'));
try {
  const old = path.join(root, 'state.json');
  fs.writeFileSync(old, 'synthetic history');
  const v = new VaultManager(root);
  assert.equal(v.ensureStructure().status, 'removed');
  assert.equal(v.readBelief('synthetic'), null);
  assert.throws(() => v.writeBelief({}), /removed/);
  assert.throws(() => v.writeAction('test', 'synthetic'), /removed/);
  assert.equal(new VaultObserver(root).stats().measurement_available, false);
  const g = WorkGraphStore.forRepository(root, {root});
  assert.throws(() => g.load(), WorkGraphStoreError);
  assert.throws(() => g.save({}), WorkGraphStoreError);
  assert.throws(() => g.updateRepository(root), WorkGraphStoreError);
  assert.deepEqual(fs.readdirSync(root), ['state.json']);
  assert.equal(fs.readFileSync(old, 'utf8'), 'synthetic history');
} finally { fs.rmSync(root, {recursive: true, force: true}); }
