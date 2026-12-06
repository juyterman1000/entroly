'use strict';
// Used by Argo Rollouts before and after switching the active Service.
const { performance } = require('node:perf_hooks');
async function check({ url, key, samples = 30, intervalMs = 2000, maxP95Ms = 2000,
  expectedRevision, initialDelayMs = 0 } = {}) {
  if (!url || !key || samples < 20) throw new Error('Release check configuration invalid');
  const durations = [];
  if (initialDelayMs) await new Promise(resolve => setTimeout(resolve, initialDelayMs));
  for (let i = 0; i < samples; i++) {
    const start = performance.now();
    const response = await fetch(`${url}/v1/optimize`, { method: 'POST', signal: AbortSignal.timeout(7000),
      headers: { authorization: `Bearer ${key}`, 'content-type': 'application/json' },
      body: JSON.stringify({ query: 'authentication token', token_budget: 128,
        fragments: [{ source: 'release-check', content: 'Authentication checks the session token before granting access.' }] }) });
    if (response.status !== 200) throw new Error('Release check request failed');
    const body = await response.json();
    if (expectedRevision && body.release_revision !== expectedRevision) throw new Error('Wrong release revision');
    if (body.selector !== 'qccr' || !body.selected?.some(f => f.source === 'release-check')) throw new Error('Release check content failed');
    durations.push(performance.now() - start);
    if (i + 1 < samples) await new Promise(resolve => setTimeout(resolve, intervalMs));
  }
  durations.sort((a, b) => a - b);
  if (durations[Math.ceil(samples * 0.95) - 1] > maxP95Ms) throw new Error('Release check latency failed');
  return { samples, passed: true };
}
if (require.main === module) check({ url: process.env.ENTROLY_API_URL, key: process.env.ENTROLY_API_KEY,
  expectedRevision: process.env.ENTROLY_EXPECTED_REVISION, initialDelayMs: Number(process.env.RELEASE_INITIAL_DELAY_MS || 0) })
  .then(result => console.log(JSON.stringify(result)))
  .catch(() => { console.error('Release analysis failed'); process.exitCode = 1; });
module.exports = { check };
