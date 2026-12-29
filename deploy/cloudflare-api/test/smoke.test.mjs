import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash, randomUUID } from 'node:crypto';
import { deploymentRevision, smoke } from '../scripts/smoke.mjs';

const current = randomUUID(), previous = randomUUID();
function fixture(frames, rollback = false) {
  const key = randomUUID(), waits = [];
  let index = 0;
  const pause = async ms => { waits.push(ms); };
  const fetcher = async (url, init) => {
    assert.equal(init.redirect, 'error');
    assert.equal(url.origin, 'https://example.invalid');
    const frame = frames[Math.min(index, frames.length - 1)];
    if (url.pathname === '/readyz') return Response.json({ready: true, engine_version: frame.ready ?? frame.engine});
    assert.equal(url.pathname, '/v1/optimize');
    if (!init.headers.authorization) return new Response(null, {status: frame.unauthorized ?? 401});
    assert.equal(init.headers.authorization, 'Bearer ' + key);
    index++;
    const { fragments } = JSON.parse(init.body);
    const sha256 = createHash('sha256').update(fragments[0].content).digest('hex');
    return Response.json({ schema_version: 'entroly-hosted-selection.v1', engine_version: frame.engine,
      release_revision: frame.revision, selected: fragments, sources: [{source: 'auth.ts', sha256: frame.hash ?? sha256}] },
    {status: frame.status ?? 200, headers: {'cache-control': frame.cache ?? 'no-store'}});
  };
  return { waits, run: () => smoke({base: 'https://example.invalid', key, fetcher, pause, rollback,
    target: rollback ? previous : current}) };
}
const old = { engine: '1.0.93', revision: previous };
const next = { engine: '1.0.94', revision: current };

test('deployment waits for exact revision even on a same-engine redeploy', async () => {
  const f = fixture([old, {...next, revision: previous}, next]);
  assert.equal((await f.run()).release_revision, current);
  assert.deepEqual(f.waits, [5000, 5000]);
});
test('rollback waits out mixed responses and requires the saved revision', async () => {
  const f = fixture([next, {...old, ready: next.engine}, old], true);
  assert.equal((await f.run()).release_revision, previous);
  assert.equal(f.waits.length, 2);
});
test('stale deployment and wrong rollback are bounded failures', async () => {
  for (const f of [fixture([old]), fixture([next], true), fixture([{...old, revision: current}])]) {
    await assert.rejects(f.run, /did not converge/);
    assert.equal(f.waits.length, 11);
  }
});
test('security and integrity errors fail immediately even while propagating', async () => {
  for (const failure of [{status: 403}, {unauthorized: 200}, {hash: 'invalid'}, {cache: 'public'}]) {
    const f = fixture([{...old, ...failure}, next]);
    await assert.rejects(f.run, /Unexpected HTTP|Invalid selection contract|Invalid cache policy/);
    assert.equal(f.waits.length, 0);
  }
});
test('Wrangler output must identify exactly one Entroly deployment', () => {
  const entry = JSON.stringify({type: 'deploy', worker_name: 'entroly-api', version_id: current});
  assert.equal(deploymentRevision('{}\n' + entry + '\n'), current);
  for (const record of ['{}', entry + '\n' + entry, entry.replace(current, 'invalid'), entry.replace('entroly-api','other')]) {
    assert.throws(() => deploymentRevision(record));
  }
});
