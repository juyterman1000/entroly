#!/usr/bin/env node
// Entroly CLI — JS port of cli.py
// Zero-friction onboarding for AI coding agents.
//
// Commands:
//   entroly optimize   Generate optimized context snapshot
//   entroly serve      Start MCP server with auto-indexing
//   entroly health     Analyze codebase health (grade A-F)
//   entroly status     Check if server is running
//   entroly stats      Show session statistics
//   entroly value      Show an evidence-classified Context Value Receipt
//   entroly init       Auto-detect project + AI tool, generate MCP config
//   entroly demo       Before/after demo showing token savings
//   entroly clean      Clear cached state

const { WasmEntrolyEngine } = require('../pkg/entroly_wasm');
const { EntrolyConfig } = require('./config');
const { autoIndex } = require('./auto_index');
const { persistIndex, loadIndex } = require('./checkpoint');
const { EntrolyMCPServer } = require('./server');
const { runAutotune } = require('./autotune');
const { getTracker } = require('./value_tracker');
const {
  activationStatus,
  hookContext,
  parseHookInput,
  runHook,
} = require('./activation');
const path = require('path');
const fs = require('fs');
const os = require('os');

const VERSION = require('../package.json').version;

// ANSI colors
const colorEnabled = !Object.prototype.hasOwnProperty.call(process.env, 'NO_COLOR');
const ansi = (code) => colorEnabled ? code : '';
const C = {
  BOLD:   ansi('\x1b[1m'), GREEN: ansi('\x1b[38;5;82m'),
  CYAN:   ansi('\x1b[38;5;45m'), YELLOW: ansi('\x1b[38;5;220m'),
  RED:    ansi('\x1b[38;5;196m'), GRAY: ansi('\x1b[38;5;240m'),
  RESET:  ansi('\x1b[0m'),
};

function banner() {
  return `${C.CYAN}${C.BOLD}  Entroly${C.RESET} v${VERSION} — information-theoretic context optimization`;
}

function detectRunner(profile = null) {
  const isBun = Boolean(process.versions && process.versions.bun);
  const pkgName = process.env.ENTROLY_CLI_PACKAGE || 'entroly-wasm';
  const baseArgs = isBun ? ['--bun', pkgName, '--serve'] : ['-y', pkgName, '--serve'];
  return {
    isBun,
    pkgName,
    runner: isBun ? 'bunx' : 'npx',
    runnerPrefix: isBun ? 'bunx --bun' : 'npx',
    runnerArgs: profile ? [...baseArgs, '--profile', profile] : baseArgs,
  };
}

// ── Commands ──

function cmdServe(args = []) {
  const profile = optionValue(args, '--profile', null);
  if (profile) {
    process.env.ENTROLY_MCP_PROFILE = profile;
  }
  const server = new EntrolyMCPServer();
  server.run();
}

function cmdOptimize(args) {
  const config = new EntrolyConfig();
  const engine = new WasmEntrolyEngine();
  const indexPath = path.join(config.checkpointDir, 'index.json.gz');

  // Load persistent index
  if (loadIndex(engine, indexPath)) {
    console.error(`${C.GREEN}✓${C.RESET} Loaded persistent index (${engine.fragment_count()} fragments)`);
  }

  // Auto-index if no fragments
  if (engine.fragment_count() === 0) {
    console.error(`${C.CYAN}⏳${C.RESET} Auto-indexing codebase...`);
    const result = autoIndex(engine);
    console.error(`${C.GREEN}✓${C.RESET} Indexed ${result.files_indexed} files (${result.total_tokens.toLocaleString()} tokens) in ${result.duration_s}s`);
    persistIndex(engine, indexPath);
  }

  const budget = parseInt(args[0] || '128000', 10);
  const query = args.slice(1).join(' ') || '';

  if (!query) {
    console.error(`${C.YELLOW || ''}! Missing task. Usage: entroly-wasm optimize <budget> "<task>"${C.RESET || ''}`);
    console.error(`  Example: entroly-wasm optimize 8000 "fix the auth bug"`);
    process.exit(2);
  }
  if (engine.fragment_count() < 2) {
    console.error(`${C.YELLOW || ''}! Only ${engine.fragment_count()} fragment indexed — cd into a real repo before optimizing.${C.RESET || ''}`);
    process.exit(2);
  }

  engine.advance_turn();
  const result = engine.optimize(budget, query);

  // Persist after optimization
  persistIndex(engine, indexPath);

  console.log(JSON.stringify(result, null, 2));
}

function cmdHealth() {
  const config = new EntrolyConfig();
  const engine = new WasmEntrolyEngine();
  const indexPath = path.join(config.checkpointDir, 'index.json.gz');

  loadIndex(engine, indexPath);
  if (engine.fragment_count() === 0) {
    console.error(`${C.CYAN}⏳${C.RESET} Auto-indexing codebase...`);
    autoIndex(engine);
    persistIndex(engine, indexPath);
  }

  // Don't declare a grade on an empty scan — guards against false 'A' on blank dirs.
  const n = engine.fragment_count();
  if (n < 5) {
    console.error(`${C.YELLOW || ''}! Only ${n} fragment${n===1?'':'s'} indexed — scan something with real code (cd into your repo, then retry).${C.RESET || ''}`);
    process.exit(2);
  }
  const health = engine.analyze_health();
  console.log(typeof health === 'string' ? health : JSON.stringify(health, null, 2));
}

function cmdStats() {
  const config = new EntrolyConfig();
  const engine = new WasmEntrolyEngine();
  loadIndex(engine, path.join(config.checkpointDir, 'index.json.gz'));

  const stats = engine.stats();
  console.log(typeof stats === 'string' ? stats : JSON.stringify(stats, null, 2));
}

function cmdValue(args) {
  const receipt = getTracker().getValueReceipt();
  if (args.includes('--json')) {
    console.log(JSON.stringify(receipt, null, 2));
    return;
  }
  const provider = receipt.provider_path;
  const local = receipt.local_operations;
  const legacy = receipt.legacy_unclassified;
  console.log(banner());
  console.log(`\n  ${C.BOLD}Context Value Receipt${C.RESET}`);
  console.log(`  Provider-bound: ${provider.requests_observed} requests · ${provider.input_tokens_reduced.toLocaleString()} input tokens reduced`);
  console.log(`  Modeled API input cost avoided: $${provider.modeled_input_cost_avoided_usd.toFixed(4)} (not an invoice)`);
  if (provider.unpriced_requests) {
    console.log(`  Unpriced provider traffic: ${provider.unpriced_requests} requests · ${provider.unpriced_input_tokens.toLocaleString()} reduced tokens`);
  }
  console.log(`  Local-only: ${local.operations} operations · ${local.tokens_reduced.toLocaleString()} tokens reduced · $0 claimed`);
  if (legacy.operations || legacy.tokens_reduced) {
    console.log(`  Legacy unclassified: ${legacy.operations} operations · ${legacy.tokens_reduced.toLocaleString()} tokens · $0 claimed`);
  }
  console.log(`  Pricing: ${receipt.pricing.source}, as of ${receipt.pricing.as_of}`);
}

const VALID_INIT_CLIENTS = new Set(['auto', 'cursor', 'vscode', 'windsurf', 'claude', 'codex']);
const VALID_MCP_PROFILES = new Set(['full', 'public', 'minimal']);

function runWasmSelfCheck() {
  try {
    const engine = new WasmEntrolyEngine();
    engine.ingest('export function verifyToken(t) { return t.length >= 32; }', 'selfcheck:auth.ts', 16, false);
    engine.ingest('export const DEFAULT_TIMEOUT_MS = 30000;', 'selfcheck:config.ts', 10, false);
    engine.advance_turn();
    const res = engine.optimize(64, 'verify auth token');
    return {
      ok: Boolean(res && res.selected_count > 0),
      engine: 'wasm',
      selected_count: res ? res.selected_count : 0,
    };
  } catch (err) {
    return { ok: false, engine: 'wasm', error: err.message };
  }
}

function resolveInitTargets(cwd, clientMode) {
  const explicitMap = {
    cursor: { name: 'Cursor', configPath: path.join(cwd, '.cursor', 'mcp.json'), configKey: 'mcpServers' },
    vscode: { name: 'VS Code', configPath: path.join(cwd, '.vscode', 'mcp.json'), configKey: 'servers' },
    windsurf: { name: 'Windsurf', configPath: path.join(cwd, '.windsurf', 'mcp.json'), configKey: 'mcpServers' },
    claude: { name: 'Claude Code', configPath: path.join(cwd, '.mcp.json'), configKey: 'mcpServers' },
    codex: { name: 'Codex', configPath: path.join(cwd, '.mcp.json'), configKey: 'mcpServers' },
  };
  if (clientMode !== 'auto') {
    return [explicitMap[clientMode]];
  }
  const detected = [];
  if (fs.existsSync(path.join(cwd, '.cursor'))) detected.push(explicitMap.cursor);
  if (fs.existsSync(path.join(cwd, '.vscode'))) detected.push(explicitMap.vscode);
  if (fs.existsSync(path.join(cwd, '.windsurf'))) detected.push(explicitMap.windsurf);
  if (fs.existsSync(path.join(cwd, '.claude')) || fs.existsSync(path.join(cwd, '.mcp.json'))) {
    detected.push(explicitMap.claude);
  }
  if (detected.length === 0 && fs.existsSync(path.join(os.homedir(), '.cursor'))) {
    detected.push({
      name: 'Cursor',
      configPath: path.join(os.homedir(), '.cursor', 'mcp.json'),
      configKey: 'mcpServers',
    });
  }
  return detected;
}

function mergeMcpConfigFile(target, serverSpec, dryRun = false) {
  const { configPath, configKey } = target;
  const entry = configKey === 'servers' ? { type: 'stdio', ...serverSpec } : serverSpec;
  let existing = {};
  let parseFailed = false;
  if (fs.existsSync(configPath)) {
    try {
      const parsed = JSON.parse(fs.readFileSync(configPath, 'utf-8'));
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        existing = parsed;
      } else {
        parseFailed = true;
      }
    } catch {
      parseFailed = true;
    }
  }
  if (dryRun) {
    return {
      operation: 'merge',
      config_key: configKey,
      entry: { entroly: entry },
      preserves_unrelated_configuration: !parseFailed,
    };
  }
  if (fs.existsSync(configPath)) {
    try { fs.copyFileSync(configPath, `${configPath}.entroly-backup`); } catch {}
  }
  const currentGroup = (existing[configKey] && typeof existing[configKey] === 'object' && !Array.isArray(existing[configKey]))
    ? existing[configKey]
    : {};
  existing[configKey] = { ...currentGroup, entroly: entry };
  fs.mkdirSync(path.dirname(configPath), { recursive: true });
  fs.writeFileSync(configPath, `${JSON.stringify(existing, null, 2)}\n`);
  return { written: configPath, parseFailed };
}

function cmdInit(args = []) {
  const clientMode = String(optionValue(args, '--client', 'auto')).trim().toLowerCase();
  const profile = optionValue(args, '--profile', null);
  const dryRun = args.includes('--dry-run');
  const jsonOutput = args.includes('--json');

  if (!VALID_INIT_CLIENTS.has(clientMode)) {
    console.error(`Unsupported --client "${clientMode}". Expected one of: auto, cursor, vscode, windsurf, claude, codex`);
    process.exit(2);
  }
  if (profile !== null && !VALID_MCP_PROFILES.has(profile)) {
    console.error(`Unsupported --profile "${profile}". Expected one of: minimal, public, full`);
    process.exit(2);
  }

  const { isBun, pkgName, runner, runnerPrefix, runnerArgs } = detectRunner(profile);
  const serverSpec = {
    command: runner,
    args: runnerArgs,
    ...(profile ? { env: { ENTROLY_MCP_PROFILE: profile } } : {}),
  };

  const cwd = process.cwd();
  const selfCheck = runWasmSelfCheck();
  const targets = resolveInitTargets(cwd, clientMode);

  if (jsonOutput) {
    const configured = targets.map((target) => {
      const outcome = mergeMcpConfigFile(target, serverSpec, dryRun);
      return dryRun
        ? { name: target.name, config_path: target.configPath, dry_run: true, preview: outcome }
        : { name: target.name, config_path: outcome.written, dry_run: false };
    });
    console.log(JSON.stringify({
      version: VERSION,
      package: pkgName,
      client_mode: clientMode,
      profile: profile || 'full',
      self_check: selfCheck,
      configured,
    }, null, 2));
    return;
  }

  console.log(banner());
  console.log();
  if (selfCheck.ok) {
    console.log(`${C.GREEN}✓${C.RESET} Engine self-check passed (${C.CYAN}wasm${C.RESET})`);
  }
  if (profile) {
    console.log(`${C.GREEN}✓${C.RESET} MCP profile: ${C.CYAN}${profile}${C.RESET}`);
  }

  if (targets.length === 0) {
    console.log(`  No IDE detected in ${cwd}.`);
    console.log(`  Configure a client explicitly:`);
    console.log(`    ${C.CYAN}${runnerPrefix} ${pkgName} init --client claude${C.RESET}`);
    console.log(`    ${C.CYAN}${runnerPrefix} ${pkgName} init --client cursor${C.RESET}`);
    console.log(`    ${C.CYAN}${runnerPrefix} ${pkgName} init --client vscode${C.RESET}`);
    console.log(`  Or run the MCP server directly:`);
    console.log(`    ${C.CYAN}${runner} ${runnerArgs.join(' ')}${C.RESET}`);
  } else {
    for (const target of targets) {
      console.log(`${C.GREEN}✓${C.RESET} Detected: ${C.BOLD}${target.name}${C.RESET}${isBun ? ` ${C.CYAN}(using bunx)${C.RESET}` : ''}`);
      const outcome = mergeMcpConfigFile(target, serverSpec, dryRun);
      if (dryRun) {
        console.log(`  Would merge into ${C.CYAN}${target.configPath}${C.RESET}:`);
        console.log(JSON.stringify(outcome, null, 2));
      } else {
        if (outcome.parseFailed) {
          console.log(`${C.YELLOW || ''}! Existing config was unparseable; original kept at ${target.configPath}.entroly-backup${C.RESET}`);
        }
        console.log(`${C.GREEN}✓${C.RESET} Written MCP config to ${C.CYAN}${target.configPath}${C.RESET}`);
      }
    }
  }

  console.log();
  console.log(`  ${C.BOLD}Quick start:${C.RESET}`);
  console.log(`    ${C.CYAN}${runnerPrefix} ${pkgName} optimize 8000 "fix the auth bug"${C.RESET}`);
  console.log(`    ${C.CYAN}${runnerPrefix} ${pkgName} health${C.RESET}`);
  console.log(`    ${C.CYAN}${runnerPrefix} ${pkgName} demo${C.RESET}`);
}

function cmdDemo() {
  console.log(banner());
  console.log();
  console.log(`  ${C.BOLD}Before/After Demo${C.RESET}`);
  console.log();

  const engine = new WasmEntrolyEngine();

  // Create sample fragments
  const samples = [
    { content: 'function authenticate(user, pass) {\n  const hash = bcrypt.hash(pass, 10);\n  return db.users.findOne({ user, hash });\n}', source: 'file:auth.js', tokens: 45, pinned: true },
    { content: 'export const API_KEY = process.env.API_KEY;\nexport const DB_URL = process.env.DATABASE_URL;\nexport const PORT = 3000;', source: 'file:config.js', tokens: 30, pinned: false },
    { content: 'class PaymentProcessor {\n  constructor(stripe) { this.stripe = stripe; }\n  async charge(amount, currency, token) {\n    return this.stripe.charges.create({ amount, currency, source: token });\n  }\n}', source: 'file:payments.js', tokens: 55, pinned: false },
    { content: 'import { test, expect } from "vitest";\ntest("auth works", () => {\n  expect(authenticate("admin", "pass")).toBeTruthy();\n});', source: 'file:auth.test.js', tokens: 35, pinned: false },
    { content: '# API Documentation\n\n## Endpoints\n\n### POST /api/auth\nBody: { username, password }\nResponse: { token, expiresIn }\n\n### POST /api/pay\nBody: { amount, currency, token }', source: 'file:README.md', tokens: 40, pinned: false },
  ];

  for (const s of samples) engine.ingest(s.content, s.source, s.tokens, s.pinned);
  const totalTokens = samples.reduce((sum, s) => sum + s.tokens, 0);

  console.log(`  ${C.GRAY}Ingested ${samples.length} fragments (${totalTokens} tokens total)${C.RESET}`);
  console.log();

  // Without optimization (all fragments)
  console.log(`  ${C.RED}Without Entroly:${C.RESET} ${totalTokens} tokens → send everything`);
  console.log(`  ${C.GRAY}  Cost: $${(totalTokens * 0.000015).toFixed(6)}/call${C.RESET}`);
  console.log();

  // With optimization
  engine.advance_turn();
  const result = engine.optimize(80, 'fix the authentication bug');
  const optimized = result.total_tokens || 0;

  console.log(`  ${C.GREEN}With Entroly:${C.RESET} ${optimized} tokens → budget-optimized subset`);
  console.log(`  ${C.GRAY}  Cost: $${(optimized * 0.000015).toFixed(6)}/call${C.RESET}`);
  console.log(`  ${C.GREEN}  Saved: ${totalTokens - optimized} tokens (${Math.round((1 - optimized / totalTokens) * 100)}% reduction)${C.RESET}`);
  console.log();

  // Show which fragments were selected
  const selected = result.selected || [];
  if (selected.length) {
    console.log(`  ${C.BOLD}Selected fragments:${C.RESET}`);
    for (const frag of selected) {
      if (frag.variant === 'full') {
        console.log(`    ${C.GREEN}✓${C.RESET} ${frag.source} (${frag.token_count} tokens, relevance=${frag.relevance})`);
      }
    }
  }
}

function cmdGo() {
  console.log(`\n${C.CYAN}${C.BOLD}  Entroly Daemon${C.RESET} — self-evolving context engine\n`);
  console.log(`  ${C.GRAY}Auto-detecting IDE, indexing codebase, starting MCP server...${C.RESET}\n`);

  // Step 1: Init (detect IDE + write config)
  cmdInit();

  // Step 2: Serve (start MCP daemon)
  console.log(`\n  ${C.GREEN}${C.BOLD}Starting MCP server...${C.RESET}\n`);
  cmdServe();
}

function cmdGateways() {
  console.log(banner());
  console.log();
  console.log(`  ${C.BOLD}Chat Gateways${C.RESET} — stream evolution events to Telegram/Discord/Slack\n`);

  // Delegate to the standalone entrypoint in gateways.js
  const gwPath = path.join(__dirname, 'gateways.js');
  require(gwPath);
}

function cmdClean() {
  const config = new EntrolyConfig();
  const dir = config.checkpointDir;
  try {
    fs.rmSync(dir, { recursive: true, force: true });
    console.log(`${C.GREEN}✓${C.RESET} Cleaned: ${dir}`);
  } catch (e) {
    console.error(`${C.RED}✗${C.RESET} Failed to clean: ${e.message}`);
  }
}

function cmdStatus() {
  const config = new EntrolyConfig();
  const indexPath = path.join(config.checkpointDir, 'index.json.gz');
  const hasIndex = fs.existsSync(indexPath);
  const runtime = (process.versions && process.versions.bun)
    ? `Bun v${process.versions.bun}`
    : `Node.js ${process.version}`;
  console.log(`${C.BOLD}Entroly Status${C.RESET}`);
  console.log(`  Version:    ${VERSION}`);
  console.log(`  Runtime:    ${runtime}`);
  console.log(`  Engine:     Wasm (standalone)`);
  console.log(`  Index:      ${hasIndex ? C.GREEN + '✓ persistent index found' + C.RESET : C.YELLOW + '⚠ no index (run optimize first)' + C.RESET}`);
  console.log(`  Checkpoint: ${config.checkpointDir}`);
}

function cmdAutotune(args) {
  const iterations = parseInt(args[0] || '100', 10);
  const benchOnly = args.includes('--bench-only');
  console.log(banner());
  console.log();
  console.log(`  ${C.BOLD}Autotune${C.RESET} — autonomous self-tuning loop`);
  console.log(`  Iterations: ${iterations}${benchOnly ? ' (bench-only)' : ''}`);
  console.log();
  runAutotune(iterations, 5000, benchOnly);
}

function optionValue(args, name, fallback) {
  const index = args.indexOf(name);
  return index >= 0 && index + 1 < args.length ? args[index + 1] : fallback;
}

function cmdActivation(args) {
  const action = args[0];
  const rest = args.slice(1);
  if (action === 'status') {
    const project = optionValue(rest, '--project', process.cwd());
    console.log(JSON.stringify(activationStatus(project), null, 2));
    return;
  }
  if (action !== 'hook') {
    console.error('Usage: entroly activation hook|status [options]');
    process.exitCode = 2;
    return;
  }
  const host = optionValue(rest, '--host', 'auto');
  const outputFormat = optionValue(rest, '--output-format', 'auto');
  const tokenBudget = optionValue(rest, '--budget', '1200');
  const maxFiles = optionValue(rest, '--max-files', '200');
  let result;
  try {
    result = runHook(parseHookInput(fs.readFileSync(0, 'utf8')), {
      host,
      tokenBudget,
      maxFiles,
    });
  } catch (error) {
    const event = host === 'gemini' ? 'BeforeAgent' : 'UserPromptSubmit';
    result = {
      hookSpecificOutput: {
        hookEventName: event,
        additionalContext:
          `Entroly activation failed before parsing the host event: ${error.name}. ` +
          'Continue the task and report the integration as inactive.',
      },
      suppressOutput: true,
    };
  }
  const resolvedFormat = outputFormat === 'auto'
    ? (host === 'kiro' ? 'context' : 'json')
    : outputFormat;
  console.log(resolvedFormat === 'context' ? hookContext(result) : JSON.stringify(result));
}

function cmdHelp() {
  const { runnerPrefix, pkgName } = detectRunner();
  console.log(banner());
  console.log();
  console.log(`  ${C.BOLD}Usage:${C.RESET} ${pkgName} [command] [options]`);
  console.log();
  console.log(`  ${C.BOLD}Commands:${C.RESET}`);
  console.log(`    ${C.CYAN}go${C.RESET}         ${C.BOLD}One command: detect IDE → index → start daemon${C.RESET} (default)`);
  console.log(`    ${C.CYAN}serve${C.RESET}      Start MCP server (stdio JSON-RPC; supports --profile minimal|public|full)`);
  console.log(`    ${C.CYAN}optimize${C.RESET}   Generate optimized context (args: [budget] [query...])`);
  console.log(`    ${C.CYAN}health${C.RESET}     Analyze codebase health (grade A-F)`);
  console.log(`    ${C.CYAN}demo${C.RESET}       Before/after demo showing token savings`);
  console.log(`    ${C.CYAN}gateways${C.RESET}   Stream evolution events to Telegram/Discord/Slack`);
  console.log(`    ${C.CYAN}init${C.RESET}       Configure MCP client (--client auto|cursor|vscode|claude|windsurf --profile minimal|public|full)`);
  console.log(`    ${C.CYAN}stats${C.RESET}      Show session statistics`);
  console.log(`    ${C.CYAN}value${C.RESET}      Show evidence-classified context value`);
  console.log(`    ${C.CYAN}status${C.RESET}     Check environment status`);
  console.log(`    ${C.CYAN}autotune${C.RESET}   Run autonomous self-tuning (args: [iterations] [--bench-only])`);
  console.log(`    ${C.CYAN}activation${C.RESET} Run or inspect deterministic host-hook activation`);
  console.log(`    ${C.CYAN}clean${C.RESET}      Clear cached state`);
  console.log();
  console.log(`  ${C.BOLD}Examples:${C.RESET}`);
  console.log(`    ${C.GRAY}${runnerPrefix} ${pkgName}${C.RESET}                              ${C.GRAY}# auto-detect + start${C.RESET}`);
  console.log(`    ${C.GRAY}${runnerPrefix} ${pkgName} init --client vscode --profile minimal${C.RESET}`);
  console.log(`    ${C.GRAY}${runnerPrefix} ${pkgName} optimize 8000 "fix the auth bug"${C.RESET}`);
  console.log(`    ${C.GRAY}${runnerPrefix} ${pkgName} health${C.RESET}`);
  console.log(`    ${C.GRAY}${runnerPrefix} ${pkgName} gateways${C.RESET}`);
}

// ── Main ──
const [,, cmd, ...args] = process.argv;

switch (cmd) {
  case 'go': case undefined: cmdGo(); break;
  case 'serve': case '--serve': case 'server': cmdServe(args); break;
  case 'optimize': case 'opt': cmdOptimize(args); break;
  case 'health': cmdHealth(); break;
  case 'stats': cmdStats(); break;
  case 'value': cmdValue(args); break;
  case 'init': cmdInit(args); break;
  case 'demo': cmdDemo(); break;
  case 'gateways': case 'gateway': cmdGateways(); break;
  case 'clean': cmdClean(); break;
  case 'status': cmdStatus(); break;
  case 'autotune': case 'tune': cmdAutotune(args); break;
  case 'activation': cmdActivation(args); break;
  case '--version': case '-v': console.log(VERSION); break;
  case '--help': case '-h': cmdHelp(); break;
  default:
    console.error(`Unknown command: ${cmd}`);
    cmdHelp();
    process.exit(1);
}
