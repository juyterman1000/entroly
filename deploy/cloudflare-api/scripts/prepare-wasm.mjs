import { createRequire } from 'node:module';
import { readFileSync, mkdirSync, writeFileSync, copyFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
const require = createRequire(import.meta.url);
const root = dirname(dirname(fileURLToPath(import.meta.url)));
const packageRoot = dirname(require.resolve('entroly-wasm/package.json'));
const version = JSON.parse(readFileSync(join(packageRoot, 'package.json'), 'utf8')).version;
if (version !== '1.0.93') throw new Error('Revalidate the WASM adapter before upgrading the engine');
const source = readFileSync(join(packageRoot, 'pkg/entroly_wasm.js'), 'utf8');
const marker = 'const wasmPath = `${__dirname}/entroly_wasm_bg.wasm`;';
if (source.split(marker).length !== 2) throw new Error('Unexpected upstream WASM loader; refusing to patch');
const body = source.slice(0, source.indexOf(marker));
if (/require\(|__dirname|module\.exports/.test(body)) throw new Error('Unexpected Node dependency in WASM glue');
mkdirSync(join(root, 'generated'), { recursive: true });
// Preserve all published wasm-bindgen glue and the exact published WASM bytes.
// Only replace its Node filesystem loader with a supplied compiled module.
// Only the pure selector is exposed, without any stateful Entroly engine APIs.
writeFileSync(join(root, 'generated/engine.cjs'), `// Generated from entroly-wasm@${version}; do not edit.\nmodule.exports = function createEngine(wasmModule) {\nconst exports = {};\n${body}\nlet wasm = new WebAssembly.Instance(wasmModule, __wbg_get_imports()).exports;\nwasm.__wbindgen_start();\nreturn { qccr_select: exports.qccr_select, memoryBytes: () => wasm.memory.buffer.byteLength };\n};\n`);
copyFileSync(join(packageRoot, 'pkg/entroly_wasm_bg.wasm'), join(root, 'generated/engine.wasm'));
console.log(`Prepared the unchanged Entroly ${version} WASM engine for Workers`);
