# entroly

Node/WASM package for Entroly, an auditable context engineering control plane
for AI agents with local compression, recovery, receipts, and verification.

This package installs the current Node/WebAssembly Entroly runtime by depending
on [`entroly-wasm`](https://www.npmjs.com/package/entroly-wasm), then exposes a
short `entroly` binary that delegates to `entroly-wasm`. It is also the portable
Codex plugin package: the hook, MCP manifest, launcher, and skill ship together
with that local runtime dependency.

## Choose your path

| Goal | Command |
|---|---|
| **One-command IDE / MCP setup** (`cursor`, `vscode`, `claude`, `windsurf`, `codex`) | `npx -y entroly init --client auto --profile minimal` |
| **Node / TypeScript SDK** (ESM & CommonJS) | `npm install entroly` → `import { EntrolyEngine, createContextReceipt } from "entroly"` |
| **Cloudflare Workers / Edge / Browser WASM** (zero Node `fs`) | `import { createEdgeEngine } from "entroly/edge"` |
| **Zero-install MCP server** | `npx -y entroly-mcp serve` |
| **Full Python CLI, SDK & Proxy** | `pip install -U entroly` |

## Codex plugin

```console
codex plugin marketplace add juyterman1000/entroly --ref main
codex plugin add entroly@entroly-public
```

Restart Codex and trust the bundled hook. After the next task, inspect the
activation evidence with `entroly activation status`. Raw prompt and session
text are not stored in activation receipts.

## Install

```bash
npm install -g entroly
```

Or run the same published package without a global install:

```bash
npx -y entroly@latest --help
pnpm dlx entroly@latest --help
bunx --bun entroly@latest --help
```

Package runners download Entroly into their own tool cache. Pin
`entroly@X.Y.Z` instead of `@latest` when reproducibility matters.

Equivalent direct package:

```bash
npm install -g entroly-wasm
```

For the fullest CLI/SDK/proxy path, use the Python package:

```bash
pip install -U entroly
entroly verify-claims
entroly simulate
```

## Usage

```bash
entroly demo
entroly status
entroly serve
entroly optimize 8000 "fix the auth bug"
entroly health
entroly value
```

`entroly value` emits the same evidence-classified receipt shape as the Python
runtime. npm/MCP/local reductions report tokens with `$0` claimed unless a
provider-bound path is explicitly observed.

## SDK usage (ESM, CommonJS, and Edge / Workers)

```ts
// Node.js / Bun / TypeScript (ESM or CommonJS)
import { EntrolyEngine, createContextReceipt } from "entroly";

const engine = new EntrolyEngine();
engine.ingest("export function verifyToken(t: string) { return t.length >= 32; }", "src/auth.ts", 0, false);
engine.advance_turn();
const bundle = engine.optimize(4000, "verify auth token");
```

```ts
// Cloudflare Workers / Vercel Edge / Browser (zero Node fs/path builtins)
import wasmModule from "entroly-wasm/pkg/entroly_wasm_bg.wasm";
import { createEdgeEngine } from "entroly/edge";

const edge = createEdgeEngine(wasmModule);
const selected = edge.qccrSelect(
  [{ source: "auth.ts", content: "export function verifyToken(t) { return t.length >= 32; }" }],
  "verify auth token",
  512,
);
```

## MCP setup

Auto-configure Cursor, VS Code (`.vscode/mcp.json` `"servers"` schema), Claude Code (`.mcp.json`), or Windsurf:

```bash
npx -y entroly init
# Or target an explicit client and the compact 7-tool minimal profile:
npx -y entroly init --client vscode --profile minimal
```

For Node.js MCP clients that accept JSON config:

```json
{
  "mcpServers": {
    "entroly": {
      "command": "npx",
      "args": ["-y", "entroly-wasm", "serve"]
    }
  }
}
```

For Bun MCP clients:

```json
{
  "mcpServers": {
    "entroly": {
      "command": "bunx",
      "args": ["--bun", "entroly-wasm", "serve"]
    }
  }
}
```

Claude Code subscription users usually get the smoothest path from the Python
package:

```bash
pip install -U entroly
claude mcp add entroly -- entroly
```

Proxy mode is optional and intended for users who control provider API keys.
