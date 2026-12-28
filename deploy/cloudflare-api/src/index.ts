import compiledEngine from '../generated/engine.wasm';
import createEngine from '../generated/engine.cjs';

const MAX_BODY_BYTES = 16 * 1024;
const ENGINE_VERSION = '1.0.94';
// Reuse only the synchronous stateless selector and its compiled-regex cache.
// No request object, fragment, key or result is assigned to module-level state.
// Warm its lazy tables at startup rather than spending Free-plan request CPU.
let selector: ReturnType<typeof createSelector> | undefined = createSelector();
function createSelector() {
  const engine = createEngine(compiledEngine);
  const warmup = JSON.stringify(Array.from({ length: 16 }, (_, i) => ({ source: `warmup-${i}`,
    content: 'Authentication verifies the bearer token. Configuration sets the token validator. '.repeat(8) })));
  for (let i = 0; i < 32; i++) engine.qccr_select(warmup, 4096, 'authentication token validator', '{}', '[]');
  return engine;
}
type Fragment = { source: string; content: string };
type Input = { query: string; token_budget: number; fragments: Fragment[] };

function object(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}
function fragment(value: unknown): value is Fragment {
  return object(value) && typeof value.source === 'string' && value.source.length > 0 && value.source.length <= 256
    && typeof value.content === 'string' && value.content.trim().length > 0;
}
function validInput(value: unknown): value is Input {
  if (!object(value) || typeof value.query !== 'string' || !value.query.trim() || value.query.length > 1024
    || typeof value.token_budget !== 'number' || !Number.isInteger(value.token_budget)
    || value.token_budget < 64 || value.token_budget > 4096 || !Array.isArray(value.fragments)
    || value.fragments.length < 1 || value.fragments.length > 16 || !value.fragments.every(fragment)) return false;
  return new Set(value.fragments.map(f => f.source)).size === value.fragments.length;
}
function reply(status: number, body: unknown): Response {
  return Response.json(body, { status, headers: { 'cache-control': 'no-store',
    'x-content-type-options': 'nosniff', ...([429, 503].includes(status) ? { 'retry-after': '60' } : {}) } });
}
function hashes(env: Env): string[] | null {
  try {
    const value: unknown = JSON.parse(env.ENTROLY_API_KEY_HASHES);
    if (!Array.isArray(value) || value.length < 1 || value.length > 32) return null;
    const active: string[] = [];
    const seen = new Set<string>();
    const now = Math.floor(Date.now() / 1000);
    for (const record of value) {
      // Existing deployments use digest strings. New rotations can bound
      // the overlap with an absolute Unix expiration in seconds.
      const legacy = typeof record === 'string';
      if (!legacy && !object(record)) return null;
      const hash = legacy ? record : record.sha256;
      const expiry = legacy ? null : record.expires_at;
      if (typeof hash !== 'string' || !/^[0-9a-f]{64}$/.test(hash) || seen.has(hash)) return null;
      seen.add(hash);
      if (!legacy) {
        if (typeof expiry !== 'number' || !Number.isSafeInteger(expiry) || expiry <= 0 || expiry > 253402300799) return null;
        if (expiry <= now) continue;
      }
      active.push(hash);
    }
    return active.length ? active : null;
  } catch { return null; }
}
function unhex(value: string): Uint8Array {
  return Uint8Array.from(value.match(/../g) || [], byte => Number.parseInt(byte, 16));
}
function hex(value: ArrayBuffer): string {
  return [...new Uint8Array(value)].map(byte => byte.toString(16).padStart(2, '0')).join('');
}
async function readInput(request: Request): Promise<{ input: unknown; bytes: number } | 'large' | 'invalid'> {
  const length = Number(request.headers.get('content-length'));
  if (Number.isFinite(length) && length > MAX_BODY_BYTES) return 'large';
  const reader = request.body?.getReader();
  if (!reader) return 'invalid';
  const parts: Uint8Array[] = []; let bytes = 0;
  try {
    while (true) {
      const part = await reader.read();
      if (part.done) break;
      bytes += part.value.byteLength;
      if (bytes > MAX_BODY_BYTES) { await reader.cancel(); return 'large'; }
      parts.push(part.value);
    }
    const body = new Uint8Array(bytes); let offset = 0;
    for (const part of parts) { body.set(part, offset); offset += part.byteLength; }
    return { input: JSON.parse(new TextDecoder('utf-8', { fatal: true, ignoreBOM: false }).decode(body)), bytes };
  } catch { return 'invalid'; }
}
function select(input: Input): Fragment[] {
  // This call is synchronous: requests cannot interleave inside the WASM engine.
  // Only QCCR is exposed; no stateful Entroly engine, index or checkpoint exists.
  let selected: unknown;
  try {
    selector ??= createSelector();
    selected = JSON.parse(selector.qccr_select(JSON.stringify(input.fragments), input.token_budget, input.query, '{}', '[]'));
  } catch (error) {
    selector = undefined;
    throw error;
  }
  // QCCR assembles sentence excerpts, so their bytes need not form a single
  // contiguous input substring. Source commitments below refer to full inputs.
  const originals = new Set(input.fragments.map(f => f.source));
  if (!Array.isArray(selected) || !selected.every(fragment)
    || selected.some(f => !originals.has(f.source))
    || new Set(selected.map(f => f.source)).size !== selected.length) throw new Error('invalid_selection');
  return selected;
}

function unauthorized(): Response {
  console.warn(JSON.stringify({ event: 'authentication_failed', status: 401 }));
  return reply(401, { error: 'unauthorized' });
}

export default {
  async fetch(request, env): Promise<Response> {
    const url = new URL(request.url);
    if (request.method === 'GET' && url.pathname === '/readyz') {
      return reply(hashes(env) ? 200 : 503, { ready: Boolean(hashes(env)), engine_version: ENGINE_VERSION });
    }
    if (request.method !== 'POST' || url.pathname !== '/v1/optimize') return reply(404, { error: 'not_found' });
    if (url.search) return reply(400, { error: 'unexpected_query' });
    // This header is populated at the Cloudflare edge. Never use forwarded
    // IPs for authorization or copy them into application logs.
    const client = request.headers.get('cf-connecting-ip');
    if (client) {
      try {
        if (!(await env.INGRESS_RATE_LIMITER.limit({ key: client })).success) {
          console.warn(JSON.stringify({ event: 'ingress_throttled', status: 429 }));
          return reply(429, { error: 'rate_limit_exceeded' });
        }
      } catch { return reply(503, { error: 'limiter_unavailable' }); }
    }
    const allowed = hashes(env);
    if (!allowed) return reply(503, { error: 'service_not_configured' });
    const authorization = request.headers.get('authorization') || '';
    if (!authorization.startsWith('Bearer ') || authorization.length > 256) return unauthorized();
    const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(authorization.slice(7)));
    let authorized = 0;
    for (const candidate of allowed) authorized |= Number(crypto.subtle.timingSafeEqual(digest, unhex(candidate)));
    if (!authorized) return unauthorized();
    try {
      if (!(await env.CLIENT_RATE_LIMITER.limit({ key: hex(digest) })).success
        || !(await env.SERVICE_RATE_LIMITER.limit({ key: 'all-clients' })).success) {
        console.warn(JSON.stringify({ event: 'authenticated_throttled', status: 429 }));
        return reply(429, { error: 'rate_limit_exceeded' });
      }
      if (!/^application\/json(?:\s*;|$)/i.test(request.headers.get('content-type') || '')) return reply(415, { error: 'json_required' });
      const parsed = await readInput(request);
      if (parsed === 'large') return reply(413, { error: 'body_too_large', max_bytes: MAX_BODY_BYTES });
      if (parsed === 'invalid' || !validInput(parsed.input)) return reply(400, { error: 'invalid_request' });
      const input = parsed.input;
      const selected = select(input);
      const sources = await Promise.all(input.fragments.map(async f => ({ source: f.source,
        sha256: hex(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(f.content))) })));
      console.log(JSON.stringify({ event: 'optimization_completed', status: 200, input_bytes: parsed.bytes,
        fragments: input.fragments.length, selected: selected.length, engine_version: ENGINE_VERSION }));
      return reply(200, { schema_version: 'entroly-hosted-selection.v1', engine_version: ENGINE_VERSION,
        selector: 'qccr', selected, sources, token_budget: input.token_budget,
        release_revision: env.CF_VERSION_METADATA.id,
        token_counting: 'engine estimates; verify with the target model tokenizer',
        recovery: 'Retain original inputs locally. This service stores no recovery copies.',
        quality: 'Selection may omit relevant evidence; no answer-quality or provider-cost guarantee.' });
    } catch {
      console.error(JSON.stringify({ event: 'optimization_failed', status: 500 }));
      return reply(500, { error: 'optimization_failed' });
    }
  },
} satisfies ExportedHandler<Env>;
