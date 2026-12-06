'use strict';
const assert = require('node:assert/strict');
async function smoke() {
  const url = process.env.ENTROLY_API_URL;
  const key = process.env.ENTROLY_API_KEY;
  if (!url || !key) throw new Error('Set ENTROLY_API_URL and ENTROLY_API_KEY');
  const response = await fetch(`${url}/v1/optimize`, {
    method: 'POST', signal: AbortSignal.timeout(15000),
    headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({ query: 'authentication session token', token_budget: 128,
      fragments: [{ source: 'smoke-auth', content: 'Authentication checks the session token before granting access.' }] }),
  });
  assert.equal(response.status, 200, 'optimization HTTP status');
  const body = await response.json();
  assert.equal(body.selector, 'qccr');
  assert.ok(body.selected.some(f => f.source === 'smoke-auth'), 'real source must be selected');
  assert.equal(body.sources.length, 1);
  console.log('Authenticated optimization smoke check passed');
}
smoke().catch(() => { console.error('Authenticated optimization smoke check failed'); process.exitCode = 1; });
