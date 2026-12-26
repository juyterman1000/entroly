#!/usr/bin/env node

const { spawnSync } = require('child_process');

// Pass all arguments straight through to the Python MCP server when installed,
// and fall back automatically to the bundled local entroly-wasm engine so
// zero-Python hosts (Cursor 1-click install, npx -y entroly-mcp) work out of the box.
const args = process.argv.slice(2);

function resolveWasmCli() {
  if (process.env && process.env.ENTROLY_MCP_NO_FALLBACK === '1') {
    return null;
  }
  try {
    return require.resolve('entroly-wasm/bin/entroly-wasm.js');
  } catch (_) {
    return null;
  }
}

// Launch directly so environments without `which` or `where` still work.
const pyProcess = spawnSync('entroly', args, { stdio: 'inherit' });

if (pyProcess.error && pyProcess.error.code === 'ENOENT') {
  const wasmCli = resolveWasmCli();
  if (wasmCli) {
    // Bare `entroly` in Python starts the stdio MCP server; `entroly-wasm`
    // expects `serve` so stdout remains pure JSON-RPC without a CLI banner.
    const wasmArgs = args.length === 0 ? ['serve'] : args;
    const wasmProcess = spawnSync(process.execPath, [wasmCli, ...wasmArgs], {
      stdio: 'inherit',
    });
    if (wasmProcess.error) {
      console.error(`Error starting bundled 'entroly-wasm': ${wasmProcess.error.message}`);
      process.exit(1);
    }
    process.exit(wasmProcess.status !== null ? wasmProcess.status : 1);
  }

  console.error("=====================================================================");
  console.error("  Error: neither 'entroly' (Python) nor 'entroly-wasm' (Node) was found.");
  console.error("");
  console.error("  Please install either runtime:");
  console.error("      npm install -g entroly-mcp");
  console.error("  or");
  console.error("      pip install entroly");
  console.error("  or");
  console.error("      pipx install entroly");
  console.error("=====================================================================");
  process.exit(1);
}

if (pyProcess.error) {
  console.error(`Error starting 'entroly': ${pyProcess.error.message}`);
  process.exit(1);
}

process.exit(pyProcess.status !== null ? pyProcess.status : 1);
