'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const { createHash } = require('node:crypto');
const { startTelemetry } = require('../telemetry.cjs');
const { createService } = require('../server.cjs');
test('real OTLP traces, metrics and logs export without user content or keys', async () => {
  const exports = [];
  const receiver = http.createServer(async (req, res) => {
    const chunks = []; for await (const chunk of req) chunks.push(chunk);
    exports.push({ path: req.url, data: Buffer.concat(chunks).toString('utf8') });
    res.writeHead(200, { 'content-type': 'application/json' }); res.end('{}');
  });
  await new Promise(resolve => receiver.listen(0, '127.0.0.1', resolve));
  let app;
  try {
    const telemetry = startTelemetry({ enabled: true, endpoint: `http://127.0.0.1:${receiver.address().port}`, sampleRatio: 1 });
    const key = 'secret-bearer-key-that-must-not-be-exported';
    app = createService({ telemetry, keyHashes: [createHash('sha256').update(key).digest('hex')] });
    await new Promise(resolve => app.server.listen(0, '127.0.0.1', resolve)); await app.warmup();
    const response = await fetch(`http://127.0.0.1:${app.server.address().port}/v1/optimize`, {
      method: 'POST', headers: { authorization: `Bearer ${key}`, 'content-type': 'application/json' },
      body: JSON.stringify({ query: 'private authentication query', token_budget: 128,
        fragments: [{ source: 'private-file.js', content: 'private authentication source content' }] }),
    });
    assert.equal(response.status, 200); await response.json();
    await app.close(); app = null;
    for (const signal of ['traces', 'metrics', 'logs']) assert.ok(exports.some(e => e.path === `/v1/${signal}`), `missing OTLP ${signal}`);
    const data = JSON.stringify(exports);
    assert.match(data, /entroly-api/);
    assert.doesNotMatch(data, /secret-bearer|private authentication|private-file/);
  } finally {
    if (app) await app.close();
    await new Promise(resolve => receiver.close(resolve));
  }
});
