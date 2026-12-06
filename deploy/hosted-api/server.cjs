'use strict';
const http = require('node:http');
const { Worker } = require('node:worker_threads');
const { createHash, timingSafeEqual } = require('node:crypto');
const { performance } = require('node:perf_hooks');
const path = require('node:path');
const { noop, startTelemetry } = require('./telemetry.cjs');

const LIMIT_BYTES = 256 * 1024;
const DEADLINE_MS = 5000;
const WORKER = path.join(__dirname, 'optimize.cjs');
const BUCKETS = [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10];

function validate(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
  if (typeof value.query !== 'string' || !value.query.trim() || value.query.length > 4096) return false;
  if (!Number.isInteger(value.token_budget) || value.token_budget < 64 || value.token_budget > 32768) return false;
  if (!Array.isArray(value.fragments) || !value.fragments.length || value.fragments.length > 100) return false;
  const sources = new Set();
  for (const f of value.fragments) {
    if (!f || typeof f.source !== 'string' || !f.source.length || f.source.length > 256 ||
        typeof f.content !== 'string' || !f.content.trim() || sources.has(f.source)) return false;
    sources.add(f.source);
  }
  return true;
}

function runWorker(input, workers, workerFile = WORKER, deadline = DEADLINE_MS) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(workerFile, { workerData: input, resourceLimits: { maxOldGenerationSizeMb: 128 } });
    workers.add(worker);
    let finished = false;
    const finish = async (error, value) => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      // Termination releases this request's WASM linear memory, even on success.
      await worker.terminate();
      workers.delete(worker);
      if (error) reject(error); else resolve(value);
    };
    const timer = setTimeout(() => finish(Object.assign(new Error('deadline'), { status: 504 })), deadline);
    worker.once('message', value => value.error ? finish(new Error('engine')) : finish(null, value));
    worker.once('error', () => finish(new Error('engine')));
    worker.once('exit', () => finish(new Error('worker_exit')));
  });
}

function createService({ keyHashes, maxWorkers = 2, workerFile = WORKER, deadline = DEADLINE_MS,
  ratePerMinute = 60, telemetry = noop } = {}) {
  if (!Array.isArray(keyHashes) || !keyHashes.length || keyHashes.length > 100 ||
      keyHashes.some(k => typeof k !== 'string' || !/^[0-9a-f]{64}$/.test(k))) {
    throw new Error('ENTROLY_API_KEY_HASHES must contain 1-100 SHA-256 hex digests');
  }
  const keys = keyHashes.map(k => Buffer.from(k, 'hex'));
  const quotas = new Map();
  const workers = new Set();
  const counters = { 200: 0, 500: 0, 503: 0, 504: 0 };
  const durations = BUCKETS.map(() => 0);
  let count = 0, sum = 0, active = 0, ready = false, draining = false, latencyGood = 0, rateLimited = 0;
  function send(res, status, body) {
    if (res.destroyed || res.writableEnded) return;
    res.writeHead(status, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store',
      'X-Content-Type-Options': 'nosniff', ...([429, 503].includes(status) ? { 'Retry-After': status === 429 ? '60' : '1' } : {}) });
    res.end(JSON.stringify(body));
  }
  function metrics() {
    const lines = ['# TYPE entroly_api_requests_total counter'];
    for (const [status, n] of Object.entries(counters)) lines.push(`entroly_api_requests_total{status="${status}"} ${n}`);
    lines.push('# TYPE entroly_api_duration_seconds histogram');
    BUCKETS.forEach((b, i) => lines.push(`entroly_api_duration_seconds_bucket{le="${b}"} ${durations[i]}`));
    lines.push(`entroly_api_duration_seconds_bucket{le="+Inf"} ${count}`,
      `entroly_api_duration_seconds_count ${count}`, `entroly_api_duration_seconds_sum ${sum}`,
      '# TYPE entroly_api_active_requests gauge', `entroly_api_active_requests ${active}`,
      '# TYPE entroly_api_latency_good_total counter', `entroly_api_latency_good_total ${latencyGood}`,
      '# TYPE entroly_api_rate_limited_total counter', `entroly_api_rate_limited_total ${rateLimited}`);
    return lines.join('\n') + '\n';
  }
  const server = http.createServer(async (req, res) => {
    if (req.url === '/livez' && req.method === 'GET') return send(res, 200, { status: 'alive' });
    if (req.url === '/readyz' && req.method === 'GET') return send(res, ready && !draining ? 200 : 503, { ready: ready && !draining });
    if (req.url === '/metrics' && req.method === 'GET') {
      res.writeHead(200, { 'Content-Type': 'text/plain; version=0.0.4' }); return res.end(metrics());
    }
    if (req.url !== '/v1/optimize' || req.method !== 'POST') return send(res, 404, { error: 'not_found' });
    const auth = req.headers.authorization || '';
    const digest = createHash('sha256').update(auth.startsWith('Bearer ') ? auth.slice(7) : '').digest();
    // Evaluate every configured key, avoiding an early return that reveals its index.
    const authorized = keys.reduce((found, key) => Number(timingSafeEqual(key, digest)) | found, 0);
    if (!auth.startsWith('Bearer ') || !authorized) return send(res, 401, { error: 'unauthorized' });
    if (!/^application\/json(?:\s*;|$)/i.test(req.headers['content-type'] || '')) return send(res, 415, { error: 'json_required' });
    const parts = []; let bytes = 0, input;
    try {
      for await (const part of req) {
        bytes += part.length;
        if (bytes > LIMIT_BYTES) { send(res, 413, { error: 'body_too_large' }); return; }
        parts.push(part);
      }
      const parsed = JSON.parse(Buffer.concat(parts).toString('utf8'));
      if (!validate(parsed)) return send(res, 400, { error: 'invalid_request' });
      // Copy only the public contract; clients cannot select worker settings.
      input = { query: parsed.query, token_budget: parsed.token_budget,
        fragments: parsed.fragments.map(f => ({ source: f.source, content: f.content })) };
    } catch { return send(res, 400, { error: 'invalid_json' }); }
    const quotaKey = digest.toString('hex'), now = Date.now();
    let quota = quotas.get(quotaKey);
    if (!quota || now - quota.start >= 60000) { quota = { start: now, count: 0 }; quotas.set(quotaKey, quota); }
    if (quota.count >= ratePerMinute) {
      rateLimited++; telemetry.limited();
      return send(res, 429, { error: 'rate_limit_exceeded' });
    }
    quota.count++;
    // SLI denominator: authenticated, valid optimization requests; overload counts as failure.
    const start = performance.now(), span = telemetry.start(); let status = 500, admitted = false;
    try {
      if (!ready || draining || active >= maxWorkers) { status = 503; return send(res, status, { error: 'capacity_unavailable' }); }
      active++; admitted = true;
      const result = await runWorker(input, workers, workerFile, deadline);
      status = 200; send(res, status, { ...result, release_revision: process.env.ENTROLY_REVISION || 'local' });
    } catch (error) { status = error.status || 500; send(res, status, { error: status === 504 ? 'deadline_exceeded' : 'optimization_failed' }); }
    finally {
      if (admitted) active--;
      const elapsed = (performance.now() - start) / 1000;
      counters[status]++; count++; sum += elapsed;
      if (status === 200 && elapsed <= 2) latencyGood++;
      BUCKETS.forEach((b, i) => { if (elapsed <= b) durations[i]++; });
      telemetry.finish(span, status, elapsed);
    }
  });
  server.requestTimeout = 10000;
  server.headersTimeout = 5000;
  server.keepAliveTimeout = 5000;
  server.maxConnections = 100;
  async function warmup() {
    const result = await runWorker({ query: 'authentication', token_budget: 128,
      fragments: [{ source: 'selftest', content: 'authentication validates a user session token' }] }, workers, workerFile, deadline);
    if (!Array.isArray(result.selected) || !result.selected.length) throw new Error('engine self-test failed');
    ready = true;
  }
  async function close() {
    draining = true;
    await new Promise(resolve => server.close(resolve));
    await Promise.all([...workers].map(w => w.terminate()));
    await telemetry.shutdown();
  }
  return { server, warmup, close };
}

if (require.main === module) {
  let service;
  try { service = createService({ keyHashes: JSON.parse(process.env.ENTROLY_API_KEY_HASHES || 'null'), telemetry: startTelemetry() }); }
  catch { console.error('Invalid Entroly API key-hash configuration'); process.exit(1); }
  service.server.listen(Number(process.env.PORT || 8080), '0.0.0.0');
  service.warmup().catch(() => { console.error('Entroly engine startup self-test failed'); process.exit(1); });
  let stopping = false;
  const stop = () => {
    if (stopping) return; stopping = true;
    const timer = setTimeout(() => process.exit(1), 25000); timer.unref();
    service.close().then(() => process.exit(0));
  };
  process.on('SIGTERM', stop); process.on('SIGINT', stop);
}
module.exports = { createService, runWorker, validate };
