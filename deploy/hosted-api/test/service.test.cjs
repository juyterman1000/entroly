'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const { createService, runWorker } = require('../server.cjs');
const path = require('node:path');
const key = 'test-key-with-sufficient-randomness-for-tests';
const keyHashes = [createHash('sha256').update(key).digest('hex')];
const input = { query: 'authentication session token', token_budget: 128, fragments: [
  { source: 'auth.js', content: 'Authentication validates the session token before access is granted.' },
  { source: 'weather.txt', content: 'The weather forecast predicts sunshine and light wind.' },
] };
async function start(t, options = {}) {
  const app = createService({ keyHashes, ...options });
  await new Promise(resolve => app.server.listen(0, '127.0.0.1', resolve));
  t.after(() => app.close());
  return { ...app, url: `http://127.0.0.1:${app.server.address().port}` };
}
function post(url, body = input, authorization = `Bearer ${key}`) {
  return fetch(`${url}/v1/optimize`, { method: 'POST', headers: { authorization, 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
}
test('fails closed without valid key digests', () => {
  for (const value of [undefined, [], ['plaintext'], [null]]) assert.throws(() => createService({ keyHashes: value }));
});
test('real WASM selection, auth, input validation, health and metrics', async t => {
  const app = await start(t);
  assert.equal((await fetch(`${app.url}/readyz`)).status, 503);
  await app.warmup();
  assert.equal((await fetch(`${app.url}/readyz`)).status, 200);
  assert.equal((await post(app.url, input, 'Bearer wrong')).status, 401);
  assert.equal((await post(app.url, { ...input, token_budget: -1 })).status, 400);
  assert.equal((await post(app.url, { ...input, fragments: [input.fragments[0], input.fragments[0]] })).status, 400);
  const response = await post(app.url);
  assert.equal(response.status, 200);
  const body = await response.json();
  assert.equal(body.engine_version, '1.0.93');
  assert.equal(body.selector, 'qccr');
  assert.ok(body.selected.some(f => f.source === 'auth.js'));
  assert.equal(body.sources[0].sha256, createHash('sha256').update(input.fragments[0].content).digest('hex'));
  const metrics = await (await fetch(`${app.url}/metrics`)).text();
  assert.match(metrics, /entroly_api_requests_total\{status="200"\} 1/);
  assert.doesNotMatch(metrics, /test-key|Authentication|auth\.js/);
});
test('requests have no shared document or recovery state', async t => {
  const app = await start(t); await app.warmup();
  await post(app.url);
  const other = { query: 'private bananas', token_budget: 128,
    fragments: [{ source: 'other', content: 'Private bananas belong only to the second request.' }] };
  const body = await (await post(app.url, other)).json();
  assert.deepEqual(body.sources.map(f => f.source), ['other']);
  assert.ok(body.selected.every(f => f.source === 'other'));
  assert.doesNotMatch(JSON.stringify(body), /Authentication|weather/);
});
test('body size is bounded before engine admission', async t => {
  const app = await start(t); await app.warmup();
  const huge = { ...input, fragments: [{ source: 'huge', content: 'a'.repeat(300000) }] };
  assert.equal((await post(app.url, huge)).status, 413);
});
test('overload is counted as SLO failure without blocking health', async t => {
  const app = await start(t, { maxWorkers: 0 }); await app.warmup();
  assert.equal((await post(app.url)).status, 503);
  assert.equal((await fetch(`${app.url}/livez`)).status, 200);
  assert.match(await (await fetch(`${app.url}/metrics`)).text(), /status="503"\} 1/);
});
test('worker timeout terminates CPU work', async () => {
  const workers = new Set();
  await assert.rejects(runWorker({}, workers, path.join(__dirname, 'slow-worker.cjs'), 50), error => error.status === 504);
  assert.equal(workers.size, 0);
});
test('HTTP worker deadline counts as 504; concurrent saturation preserves health', async t => {
  const app = await start(t, { maxWorkers: 1, deadline: 1000, workerFile: path.join(__dirname, 'controlled-worker.cjs') });
  await app.warmup();
  const pending = post(app.url, { ...input, query: 'deadline-test' });
  // Observe admission, rather than assuming the HTTP request already arrived.
  for (let i = 0; i < 100; i++) {
    const metrics = await (await fetch(`${app.url}/metrics`)).text();
    if (metrics.includes('entroly_api_active_requests 1')) break;
    await new Promise(resolve => setTimeout(resolve, 5));
  }
  assert.equal((await post(app.url)).status, 503);
  assert.equal((await fetch(`${app.url}/readyz`)).status, 200);
  assert.equal((await pending).status, 504);
  const metrics = await (await fetch(`${app.url}/metrics`)).text();
  assert.match(metrics, /status="504"\} 1/);
  assert.match(metrics, /status="503"\} 1/);
});
test('worker failure is counted as 500 and sanitized', async t => {
  const app = await start(t, { workerFile: path.join(__dirname, 'controlled-worker.cjs') });
  await app.warmup();
  const response = await post(app.url, { ...input, query: 'crash-test' });
  assert.equal(response.status, 500);
  assert.deepEqual(await response.json(), { error: 'optimization_failed' });
  assert.match(await (await fetch(`${app.url}/metrics`)).text(), /status="500"\} 1/);
});
test('per-key rate limit returns 429 separately from SLO failures', async t => {
  const app = await start(t, { ratePerMinute: 1 }); await app.warmup();
  assert.equal((await post(app.url)).status, 200);
  const response = await post(app.url);
  assert.equal(response.status, 429); assert.equal(response.headers.get('Retry-After'), '60');
  const metrics = await (await fetch(`${app.url}/metrics`)).text();
  assert.match(metrics, /entroly_api_rate_limited_total 1/);
  assert.match(metrics, /entroly_api_latency_good_total 1/);
  assert.match(metrics, /status="503"\} 0/);
});
