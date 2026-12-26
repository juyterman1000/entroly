// End-to-end verification of `entroly` npm SDK exports (ESM, CommonJS, Edge WASM)
// and unified Node CLI onboarding (`init`, `--client`, `--profile`).

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, "..", "..");
const wasmPkgDir = path.join(repoRoot, "entroly-wasm");
const require = createRequire(import.meta.url);

// Ensure local worktree `entroly-wasm` is resolvable from `entroly/npm-alias` without network installs.
const localNodeModules = path.join(__dirname, "node_modules");
const linkedWasm = path.join(localNodeModules, "entroly-wasm");
let createdLink = false;
if (!fs.existsSync(linkedWasm)) {
  fs.mkdirSync(localNodeModules, { recursive: true });
  fs.symlinkSync(wasmPkgDir, linkedWasm, process.platform === "win32" ? "junction" : "dir");
  createdLink = true;
}

try {
  // 1. ESM import surface
  const esmSdk = await import("./index.mjs");
  assert.equal(typeof esmSdk.EntrolyEngine, "function", "ESM EntrolyEngine export missing");
  assert.equal(typeof esmSdk.createContextReceipt, "function", "ESM createContextReceipt export missing");
  assert.equal(typeof esmSdk.createClient, "function", "ESM createClient adapter export missing");

  // 2. CommonJS require surface parity
  const cjsSdk = require("./index.js");
  assert.equal(cjsSdk.EntrolyEngine, esmSdk.EntrolyEngine, "CJS and ESM EntrolyEngine should match");
  assert.equal(typeof cjsSdk.langchainAdapter, "function", "CJS langchainAdapter export missing");

  // 3. Zero-Node-builtin Edge WebAssembly loader (`entroly/edge`)
  const rawEdgeMjs = fs.readFileSync(path.join(wasmPkgDir, "js", "edge.mjs"), "utf8");
  assert.equal(/\brequire\s*\(|__dirname|node:fs|readFileSync/.test(rawEdgeMjs), false, "edge.mjs must contain zero Node fs/require builtins");

  const { createEdgeEngine, createEdgeEngineAsync } = await import("./edge.mjs");
  const wasmBytes = fs.readFileSync(path.join(wasmPkgDir, "pkg", "entroly_wasm_bg.wasm"));

  const syncEdge = createEdgeEngine(wasmBytes);
  assert(syncEdge.memoryBytes() > 0, "Edge WASM memory should be initialized");
  const qccrOut = syncEdge.qccrSelect(
    [
      { source: "src/auth.ts", content: "export function verifyJwtSignature(token) { return token.startsWith('eyJ'); }" },
      { source: "src/styles.css", content: ".btn { color: blue; padding: 8px; }" },
    ],
    "verify jwt token signature",
    256,
  );
  assert(Array.isArray(qccrOut.selected) && qccrOut.selected.length >= 1, "Edge qccrSelect must return selected spans");
  assert.equal(qccrOut.selected[0].source, "src/auth.ts");

  const asyncEdge = await createEdgeEngineAsync(new WebAssembly.Module(wasmBytes));
  const edgeEngine = new asyncEdge.EntrolyEngine();
  const ing = edgeEngine.ingest("function add(a, b) { return a + b; }", "math.js", 12, false);
  assert.equal(ing.status, "ingested");

  // 4. Unified `entroly init` via `bin/entroly.js` (VS Code `"servers"` schema + Claude `.mcp.json` + `--profile minimal`)
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "entroly-npm-dx-"));
  try {
    const binPath = path.join(__dirname, "bin", "entroly.js");

    // VS Code explicit client + minimal profile + JSON summary
    const vscodeInit = spawnSync(
      process.execPath,
      [binPath, "init", "--client", "vscode", "--profile", "minimal", "--json"],
      { cwd: tmpDir, encoding: "utf8", env: { ...process.env, NO_COLOR: "1" } },
    );
    assert.equal(vscodeInit.status, 0, vscodeInit.stderr);
    const summary = JSON.parse(vscodeInit.stdout);
    assert.equal(summary.package, "entroly");
    assert.equal(summary.profile, "minimal");
    assert.equal(summary.self_check.ok, true);

    const vscodeMcp = JSON.parse(fs.readFileSync(path.join(tmpDir, ".vscode", "mcp.json"), "utf8"));
    assert.equal(vscodeMcp.servers.entroly.type, "stdio");
    assert(vscodeMcp.servers.entroly.args.includes("entroly"));
    assert(vscodeMcp.servers.entroly.args.includes("minimal"));
    assert.equal(vscodeMcp.servers.entroly.env.ENTROLY_MCP_PROFILE, "minimal");

    // Claude Code explicit client writes `.mcp.json` under `mcpServers`
    const claudeInit = spawnSync(
      process.execPath,
      [binPath, "init", "--client", "claude", "--json"],
      { cwd: tmpDir, encoding: "utf8", env: { ...process.env, NO_COLOR: "1" } },
    );
    assert.equal(claudeInit.status, 0, claudeInit.stderr);
    const claudeMcp = JSON.parse(fs.readFileSync(path.join(tmpDir, ".mcp.json"), "utf8"));
    assert(claudeMcp.mcpServers.entroly, "Claude .mcp.json must define mcpServers.entroly");

    // 5. Minimal MCP profile over stdio JSON-RPC (`entroly serve --profile minimal`)
    const requests = [
      { jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2024-11-05", capabilities: {}, clientInfo: { name: "dx-test", version: "1" } } },
      { jsonrpc: "2.0", id: 2, method: "tools/list", params: {} },
    ];
    const serveRes = spawnSync(
      process.execPath,
      [binPath, "serve", "--profile", "minimal"],
      {
        cwd: tmpDir,
        input: `${requests.map((r) => JSON.stringify(r)).join("\n")}\n`,
        encoding: "utf8",
        env: { ...process.env, ENTROLY_DIR: path.join(tmpDir, ".entroly"), ENTROLY_SOURCE: tmpDir },
      },
    );
    assert.equal(serveRes.status, 0, serveRes.stderr);
    const replies = serveRes.stdout.trim().split("\n").map((line) => JSON.parse(line));
    const tools = replies.find((r) => r.id === 2).result.tools.map((t) => t.name).sort();
    assert.deepEqual(tools, [
      "explain_context",
      "optimize_context",
      "recall_relevant",
      "remember_fragment",
      "verify_response",
      "work_handoff",
      "work_state",
    ]);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }

  console.log("✓ entroly npm SDK exports (ESM, CJS, Edge WASM) and unified CLI tests passed");
} finally {
  if (createdLink) {
    fs.rmSync(localNodeModules, { recursive: true, force: true });
  }
}
