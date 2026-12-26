#!/usr/bin/env node
// Generate pure-JS, zero-Node-builtin Edge/Browser WebAssembly loaders
// (js/edge.js for CJS and js/edge.mjs for pure ES modules) directly from the
// wasm-pack output in pkg/entroly_wasm.js.
//
// Why: wasm-pack `--target nodejs` appends a 5-line `require('fs').readFileSync`
// tail at the end of `pkg/entroly_wasm.js`. Every line before that marker is
// portable ES2020 glue (`TextEncoder`, `TextDecoder`, `WebAssembly`). Wrapping
// that glue in a factory function lets Cloudflare Workers, Vercel Edge, Deno,
// Bun, and browsers instantiate Entroly from a precompiled `WebAssembly.Module`
// or `BufferSource` without touching `fs`, `path`, or `__dirname`.

const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '..');
const pkgJson = JSON.parse(fs.readFileSync(path.join(root, 'package.json'), 'utf8'));
const wasmGluePath = path.join(root, 'pkg', 'entroly_wasm.js');

if (!fs.existsSync(wasmGluePath)) {
  throw new Error(`Missing ${wasmGluePath}; run wasm-pack build first.`);
}

const source = fs.readFileSync(wasmGluePath, 'utf8');
const marker = 'const wasmPath = `${__dirname}/entroly_wasm_bg.wasm`;';
const parts = source.split(marker);
if (parts.length !== 2) {
  throw new Error('Unexpected wasm-bindgen loader tail in pkg/entroly_wasm.js; refusing to generate edge glue.');
}

const body = parts[0];
if (/\brequire\s*\(|__dirname|module\.exports/.test(body)) {
  throw new Error('Unexpected Node.js builtin reference inside wasm-bindgen portable glue body.');
}

const sharedFactoryBody = `
function normalizeWasmModule(wasmSource) {
  if (wasmSource instanceof WebAssembly.Module) {
    return wasmSource;
  }
  if (wasmSource instanceof ArrayBuffer || ArrayBuffer.isView(wasmSource)) {
    return new WebAssembly.Module(wasmSource);
  }
  throw new TypeError(
    'Expected a WebAssembly.Module, ArrayBuffer, or TypedArray of WASM bytes.'
  );
}

function bindExportsFromInstance(exportsObj, getMemory) {
  return {
    ...exportsObj,
    EntrolyEngine: exportsObj.WasmEntrolyEngine,
    qccrSelect(fragments, query, budgetTokens = 4096, overrides = {}, preferred = []) {
      const payload = typeof fragments === 'string' ? fragments : JSON.stringify(fragments);
      const overridesJson = typeof overrides === 'string' ? overrides : JSON.stringify(overrides || {});
      const preferredJson = typeof preferred === 'string' ? preferred : JSON.stringify(preferred || []);
      const selected = JSON.parse(
        exportsObj.qccr_select(
          payload,
          budgetTokens >>> 0,
          String(query || ''),
          overridesJson,
          preferredJson
        )
      );
      return Array.isArray(selected) ? { selected, selected_count: selected.length } : selected;
    },
    memoryBytes() {
      return getMemory().buffer.byteLength;
    },
  };
}

function instantiateWithResolver(instantiateFn) {
  const exports = {};
  let wasm;
${body}
  return instantiateFn(__wbg_get_imports, (instanceExports) => {
    wasm = instanceExports;
    wasm.__wbindgen_start();
    return bindExportsFromInstance(exports, () => wasm.memory);
  });
}

function createEdgeEngine(wasmSource) {
  const compiled = normalizeWasmModule(wasmSource);
  return instantiateWithResolver((getImports, finalize) => {
    const instance = new WebAssembly.Instance(compiled, getImports());
    return finalize(instance.exports);
  });
}

async function createEdgeEngineAsync(wasmSource) {
  const resolved = await wasmSource;
  return instantiateWithResolver(async (getImports, finalize) => {
    const imports = getImports();
    if (resolved instanceof WebAssembly.Module) {
      const instance = await WebAssembly.instantiate(resolved, imports);
      return finalize(instance.exports);
    }
    if (typeof Response !== 'undefined' && resolved instanceof Response) {
      if (typeof WebAssembly.instantiateStreaming === 'function') {
        const streamed = await WebAssembly.instantiateStreaming(resolved, imports);
        return finalize(streamed.instance.exports);
      }
      const bytes = await resolved.arrayBuffer();
      const instantiated = await WebAssembly.instantiate(bytes, imports);
      return finalize(instantiated.instance.exports);
    }
    if (resolved instanceof ArrayBuffer || ArrayBuffer.isView(resolved)) {
      const instantiated = await WebAssembly.instantiate(resolved, imports);
      return finalize(instantiated.instance.exports);
    }
    throw new TypeError(
      'Expected a WebAssembly.Module, Response, ArrayBuffer, or TypedArray of WASM bytes.'
    );
  });
}
`;

const banner = '// Generated from pkg/entroly_wasm.js by scripts/build_edge_glue.js; do not edit manually.\n';

fs.writeFileSync(
  path.join(root, 'js', 'edge.js'),
  `${banner}${sharedFactoryBody}\nmodule.exports = { createEdgeEngine, createEdgeEngineAsync };\n`,
  'utf8'
);

fs.writeFileSync(
  path.join(root, 'js', 'edge.mjs'),
  `${banner}${sharedFactoryBody}\nexport { createEdgeEngine, createEdgeEngineAsync };\n`,
  'utf8'
);

const dts = `// TypeScript definitions for Entroly Edge / WebAssembly loader (zero Node builtins).
import type * as WasmBindings from "../pkg/entroly_wasm";

export interface EdgeQccrCandidate {
  source: string;
  content: string;
}

export type EdgeEngineSurface = typeof WasmBindings & {
  EntrolyEngine: typeof WasmBindings.WasmEntrolyEngine;
  qccrSelect(
    fragments: EdgeQccrCandidate[] | string,
    query: string,
    budgetTokens?: number,
    overrides?: Record<string, unknown> | string,
    preferred?: string[] | string
  ): { selected: Array<Record<string, unknown>>; selected_count: number };
  memoryBytes(): number;
};

export type SyncWasmSource = WebAssembly.Module | BufferSource;
export type AsyncWasmSource =
  | WebAssembly.Module
  | BufferSource
  | Response
  | Promise<Response>;

export function createEdgeEngine(wasmSource: SyncWasmSource): EdgeEngineSurface;
export function createEdgeEngineAsync(wasmSource: AsyncWasmSource): Promise<EdgeEngineSurface>;
`;

fs.writeFileSync(path.join(root, 'js', 'edge.d.ts'), dts, 'utf8');
// Keep stdout machine-readable when prepack runs under npm pack --json.
console.error(`Generated zero-fs edge glue (js/edge.js, js/edge.mjs, js/edge.d.ts) for entroly-wasm@${pkgJson.version}`);
