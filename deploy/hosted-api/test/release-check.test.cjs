'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const { check } = require('../release-check.cjs');
test('release analysis fails closed on errors, old revisions, or latency', async t => {
  let status = 200, revision = 'new';
  const server = http.createServer((req, res) => {
    req.resume();
    res.writeHead(status, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ selector: 'qccr', selected: [{ source: 'release-check' }], release_revision: revision }));
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise(resolve => server.close(resolve)));
  const config = { url: `http://127.0.0.1:${server.address().port}`, key: 'test', samples: 20, intervalMs: 0, expectedRevision: 'new' };
  assert.deepEqual(await check(config), { samples: 20, passed: true });
  status = 503; await assert.rejects(check(config), /request failed/);
  status = 200; revision = 'old'; await assert.rejects(check(config), /Wrong release revision/);
  revision = 'new'; await assert.rejects(check({ ...config, maxP95Ms: 0 }), /latency failed/);
});
