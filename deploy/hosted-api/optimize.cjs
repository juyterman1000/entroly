'use strict';
const { parentPort, workerData } = require('node:worker_threads');
const { createHash } = require('node:crypto');
// Load only the Rust/WASM binding: no MCP host, filesystem index, or telemetry.
const { qccr_select } = require('entroly-wasm/pkg/entroly_wasm.js');
const hash = text => createHash('sha256').update(text).digest('hex');
try {
  const { fragments, query, token_budget } = workerData;
  const selected = JSON.parse(qccr_select(JSON.stringify(fragments), token_budget, query, '{}', '[]'));
  const sources = new Set(fragments.map(f => f.source));
  if (!Array.isArray(selected) || selected.some(f => !sources.has(f.source) || typeof f.content !== 'string')) {
    throw new Error('invalid selection');
  }
  parentPort.postMessage({
    schema_version: 'entroly-hosted-selection.v1',
    engine_version: require('entroly-wasm/package.json').version,
    selector: 'qccr', selected,
    sources: fragments.map(f => ({ source: f.source, sha256: hash(f.content) })),
    token_budget,
    token_counting: 'engine estimates; verify with the target model tokenizer',
    recovery: 'Retain the original request locally. This service stores no recovery copies.',
    quality: 'Selection may omit relevant evidence; no answer-quality or provider-cost guarantee.',
  });
} catch {
  // Never send exception strings that may contain user content to the host/logs.
  parentPort.postMessage({ error: 'optimization_failed' });
}
