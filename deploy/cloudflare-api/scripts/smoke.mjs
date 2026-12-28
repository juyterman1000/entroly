import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
const base = process.env.ENTROLY_API_URL;
const key = process.env.ENTROLY_API_KEY;
if (!base || !key || !base.startsWith('https://')) throw new Error('HTTPS ENTROLY_API_URL and ENTROLY_API_KEY required');
const started = performance.now();
async function request(path, init = {}) {
  return fetch(new URL(path, base), { ...init, signal: AbortSignal.timeout(10000), redirect: 'error' });
}
const ready = await request('/readyz');
assert.equal(ready.status, 200);
const input = { query: 'How is the bearer token checked?', token_budget: 256,
  fragments: [{ source: 'auth.ts', content: 'The bearer token is checked by verifyBearer before accepting a request.' }] };
const unauthorized = await request('/v1/optimize', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(input) });
assert.equal(unauthorized.status, 401);
const response = await request('/v1/optimize', { method: 'POST', headers: {
  'content-type': 'application/json', authorization: `Bearer ${key}` }, body: JSON.stringify(input) });
assert.equal(response.status, 200);
assert.equal(response.headers.get('cache-control'), 'no-store');
const result = await response.json();
assert.equal(result.schema_version, 'entroly-hosted-selection.v1');
if (process.env.ENTROLY_ROLLBACK_CHECK === 'true') {
  // A successful rollback may restore an earlier engine.
  assert.match(result.engine_version, /^\d+\.\d+\.\d+$/);
  assert.equal(result.engine_version, (await ready.json()).engine_version);
} else {
  assert.equal(result.engine_version, '1.0.94');
}
assert.ok(result.selected.some(f => f.source === 'auth.ts' && f.content.includes('verifyBearer')));
assert.equal(result.sources[0].sha256, createHash('sha256').update(input.fragments[0].content).digest('hex'));
console.log(JSON.stringify({ smoke: 'passed', release_revision: result.release_revision,
  elapsed_ms: Math.round(performance.now() - started), note: 'End-to-end wall time, not Worker CPU time' }));
