import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { setTimeout as sleep } from 'node:timers/promises';
import { pathToFileURL } from 'node:url';

const engine = JSON.parse(readFileSync(new URL('../package.json', import.meta.url))).dependencies['entroly-wasm'];
const input = { query: 'How is the bearer token checked?', token_budget: 256,
  fragments: [{ source: 'auth.ts', content: 'The bearer token is checked by verifyBearer before accepting a request.' }] };
const expectedHash = createHash('sha256').update(input.fragments[0].content).digest('hex');
const revisionPattern = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i;

export function deploymentRevision(records) {
  const deployments = records.trim().split(/\r?\n/).map(line => JSON.parse(line))
    .filter(entry => entry.type === 'deploy' && entry.worker_name === 'entroly-api');
  if (deployments.length !== 1 || !revisionPattern.test(deployments[0].version_id)) {
    throw new Error('Expected one Entroly Worker revision from Wrangler');
  }
  return deployments[0].version_id;
}

export async function smoke({ base, key, target, rollback = false, fetcher = fetch, pause = sleep }) {
  if (!base || !key || new URL(base).protocol !== 'https:' || (rollback && !target)
    || (target !== undefined && !revisionPattern.test(target))) throw new Error('Invalid smoke configuration');
  const started = performance.now();
  const deadline = AbortSignal.timeout(90000);
  async function request(path, init, expected) {
    const response = await fetcher(new URL(path, base), { ...init, redirect: 'error',
      signal: AbortSignal.any([deadline, AbortSignal.timeout(10000)]) });
    if (response.status !== expected) throw new Error(`Unexpected HTTP ${response.status} on ${path}`);
    return response;
  }
  const post = { method: 'POST', body: JSON.stringify(input), headers: { 'content-type': 'application/json' } };
  await request('/v1/optimize', post, 401);

  // The control plane can report success before requests reach the new version.
  // Retry only healthy responses from a stale revision or a mixed edge pair.
  for (let attempt = 1; attempt <= 12; attempt++) {
    const ready = await (await request('/readyz', {}, 200)).json();
    if (ready.ready !== true) throw new Error('Worker not ready');
    const response = await request('/v1/optimize', { ...post, headers: {
      ...post.headers, authorization: 'Bearer ' + key } }, 200);
    if (response.headers.get('cache-control') !== 'no-store') throw new Error('Invalid cache policy');
    const result = await response.json();
    if (result.schema_version !== 'entroly-hosted-selection.v1' ||
        !result.selected?.some(f => f.source === 'auth.ts' && f.content?.includes('verifyBearer')) ||
        result.sources?.length !== 1 || result.sources[0].source !== 'auth.ts' ||
        result.sources[0].sha256 !== expectedHash || !revisionPattern.test(result.release_revision) ||
        !/^\d+\.\d+\.\d+$/.test(result.engine_version)) throw new Error('Invalid selection contract');

    const correctRevision = !target || result.release_revision === target;
    const consistent = ready.engine_version === result.engine_version;
    if (correctRevision && consistent && (rollback || result.engine_version === engine)) {
      return { smoke: 'passed', release_revision: result.release_revision, engine_version: result.engine_version,
        attempts: attempt, elapsed_ms: Math.round(performance.now() - started) };
    }
    if (attempt < 12) await pause(5000, undefined, { signal: deadline });
  }
  throw new Error('Worker did not converge on the expected revision and engine');
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const rollback = process.env.ENTROLY_ROLLBACK_CHECK === 'true';
  const file = process.env.ENTROLY_DEPLOY_OUTPUT;
  const target = rollback ? process.env.ENTROLY_PREVIOUS_REVISION :
    file ? deploymentRevision(readFileSync(file, 'utf8')) : undefined;
  if (process.env.GITHUB_ACTIONS && !target) throw new Error('Expected Worker revision missing');
  const result = await smoke({ base: process.env.ENTROLY_API_URL, key: process.env.ENTROLY_API_KEY, target, rollback });
  console.log(JSON.stringify(result));
}
