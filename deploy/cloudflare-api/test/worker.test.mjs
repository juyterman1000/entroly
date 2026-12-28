import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { unstable_dev } from 'wrangler';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const engine = require('entroly-wasm');
const key = crypto.randomUUID();
const hash = createHash('sha256').update(key).digest('hex');
let worker;
const fixture = {
  query: 'Where is the API authentication validated?', token_budget: 256,
  fragments: [
    { source: 'auth.ts', content: 'export function authenticate(request) { return verifyBearer(request.headers.get("Authorization")); }' },
    { source: 'theme.css', content: 'body { background: blue; color: white; }' },
  ],
};
function post(input = fixture, options = {}) {
  return worker.fetch('http://localhost/v1/optimize', { method: 'POST',
    headers: { authorization: `Bearer ${key}`, 'content-type': 'application/json', ...options.headers },
    body: JSON.stringify(input), ...options });
}
before(async () => {
  worker = await unstable_dev('src/index.ts', { config: 'wrangler.jsonc', local: true,
    ip: '127.0.0.1', port: 0, inspectorPort: 0, logLevel: 'none',
    vars: { ENTROLY_API_KEY_HASHES: JSON.stringify([hash,
      { sha256: createHash('sha256').update('expired').digest('hex'), expires_at: 1 },
      { sha256: createHash('sha256').update('rotating').digest('hex'), expires_at: Math.floor(Date.now()/1000) + 600 }]) },
    experimental: { disableExperimentalWarning: true, watch: false, disableDevRegistry: true } });
});
after(async () => { await worker?.stop(); });

test('ready and unknown routes', async () => {
  assert.equal((await worker.fetch('http://localhost/readyz')).status, 200);
  assert.equal((await worker.fetch('http://localhost/')).status, 404);
});
test('authentication rejects absent and incorrect bearer keys', async () => {
  assert.equal((await post(fixture, { headers: { 'content-type': 'application/json' } })).status, 401);
  assert.equal((await post(fixture, { headers: { authorization: 'Bearer incorrect' } })).status, 401);
});
test('rejects query credentials and respects bounded rotation overlap', async () => {
  assert.equal((await worker.fetch('http://localhost/v1/optimize?unexpected=1', { method: 'POST' })).status, 400);
  for (const [credential, status] of [['expired', 401], ['rotating', 200]]) {
    const headers = { authorization: 'Bearer ' + credential, 'content-type': 'application/json' };
    assert.equal((await post(fixture, { headers })).status, status);
  }
});
test('real Workers WASM selection matches the pinned published engine', async () => {
  const response = await post();
  assert.equal(response.status, 200);
  assert.equal(response.headers.get('cache-control'), 'no-store');
  assert.equal(response.headers.get('x-content-type-options'), 'nosniff');
  const body = await response.json();
  assert.deepEqual(body.selected, JSON.parse(engine.qccr_select(JSON.stringify(fixture.fragments), fixture.token_budget, fixture.query, '{}', '[]')));
  assert.ok(body.selected.length > 0);
  assert.equal(body.engine_version, '1.0.94');
  assert.deepEqual(body.sources, fixture.fragments.map(f => ({ source: f.source,
    sha256: createHash('sha256').update(f.content).digest('hex') })));
});
test('stateless selector does not return another request context', async () => {
  const input = { query: 'unique private marker', token_budget: 128,
    fragments: [{ source: 'private.txt', content: 'unique private marker 781abc' }] };
  assert.equal((await post(input)).status, 200);
  const response = await post();
  assert.equal(response.status, 200);
  assert.ok(!JSON.stringify(await response.json()).includes('781abc'));
});
test('rejects invalid schema and duplicate sources', async () => {
  for (const input of [null, {}, { ...fixture, token_budget: 0 },
    { ...fixture, query: ' ' }, { ...fixture, fragments: Array(17).fill(fixture.fragments[0]) },
    { ...fixture, fragments: [fixture.fragments[0], fixture.fragments[0]] }]) {
    assert.equal((await post(input)).status, 400);
  }
});
test('rejects unsupported media, malformed JSON and invalid UTF-8', async () => {
  assert.equal((await post(fixture, { headers: { authorization: `Bearer ${key}`, 'content-type': 'text/plain' } })).status, 415);
  assert.equal((await post(fixture, { body: '{' })).status, 400);
  assert.equal((await post(fixture, { body: new Uint8Array([0xff]) })).status, 400);
});
test('caps actual streamed body bytes without a content-length', async () => {
  const stream = new ReadableStream({ start(controller) {
    controller.enqueue(new TextEncoder().encode('x'.repeat(17 * 1024))); controller.close();
  } });
  assert.equal((await post(fixture, { body: stream, duplex: 'half' })).status, 413);
});
test('handles a near-limit allowed request with the real engine', async () => {
  const input = { query: 'authentication', token_budget: 4096,
    fragments: Array.from({ length: 16 }, (_, i) => ({ source: `${i}.ts`, content: 'authentication verify bearer '.repeat(30) })) };
  assert.ok(Buffer.byteLength(JSON.stringify(input)) < 16384);
  assert.equal((await post(input)).status, 200);
});
test('client rate limit returns 429 and Retry-After', async () => {
  let limited = false;
  for (let i = 0; i < 35; i++) {
    const response = await post();
    if (response.status === 429) { assert.equal(response.headers.get('retry-after'), '60'); limited = true; break; }
    assert.equal(response.status, 200);
  }
  assert.ok(limited);
});
test('invalid credential configuration fails closed', async () => {
  const unconfigured = await unstable_dev('src/index.ts', { config: 'wrangler.jsonc', local: true,
    ip: '127.0.0.1', port: 0, inspectorPort: 0, logLevel: 'none',
    vars: { ENTROLY_API_KEY_HASHES: '[]' },
    experimental: { disableExperimentalWarning: true, watch: false, disableDevRegistry: true } });
  try {
    assert.equal((await unconfigured.fetch('http://localhost/readyz')).status, 503);
    assert.equal((await unconfigured.fetch('http://localhost/v1/optimize', { method: 'POST' })).status, 503);
  } finally { await unconfigured.stop(); }
});

test('anonymous traffic is throttled independently of authenticated limits', async () => {
  let response;
  for (let i = 0; i < 125; i++) {
    response = await post(fixture, { headers: { 'cf-connecting-ip': '192.0.2.10' } });
    if (response.status === 429) break;
    assert.equal(response.status, 401);
  }
  assert.equal(response.status, 429);
  assert.equal(response.headers.get('retry-after'), '60');
});
