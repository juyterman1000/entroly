#!/usr/bin/env node
// Entroly read guard.
//
// Entroly keeps credentials out of the context it selects, but a coding agent
// can still open a credential file with its own tools, and whatever it reads
// goes to its model provider. This PreToolUse hook stops that one step short:
//
//   * Claude Code: "ask" -- the user sees the request and decides.
//   * Codex: "deny" -- Codex does not support "ask" for PreToolUse yet; it
//     marks such a hook failed and runs the tool anyway. The reason tells the
//     agent why, and ENTROLY_ALLOW_CREDENTIAL_READS=1 turns the guard off.
//
// Only files that hold credentials by convention are guarded (the same list as
// entroly/secret_guard.py and entroly-wasm/js/secret_guard.js; the tests hold
// the three to one answer). The rules are inlined so a plugin bundle never
// depends on another package's version. This guard reads tool arguments only;
// it never opens the file. A repository-wide search that happens to match
// inside a credential file is not seen here.
import { readFileSync } from "node:fs";

const SECRET_FILENAMES = new Set([
  ".netrc", ".npmrc", ".pgpass", ".pypirc", ".git-credentials", ".htpasswd",
  "credentials", "credentials.json", "id_dsa", "id_ecdsa", "id_ed25519",
  "id_rsa", "service-account.json",
]);
const SECRET_SUFFIXES = [".jks", ".key", ".keystore", ".p12", ".pem", ".pfx"];
const TEMPLATE_SUFFIXES = [".example", ".sample", ".template", ".dist"];

function isSecretFilename(name) {
  const parts = String(name).replace(/\\/g, "/").split("/");
  const base = parts[parts.length - 1].toLowerCase();
  if (SECRET_FILENAMES.has(base) || SECRET_SUFFIXES.some((s) => base.endsWith(s))) return true;
  if (base === ".env" || base.startsWith(".env.")) {
    return !TEMPLATE_SUFFIXES.some((s) => base.endsWith(s));
  }
  return false;
}

// Split shell-like text into path-like tokens and return the first credential
// file it names. Trailing glob characters are dropped, so `cat .env*` counts.
function credentialFileIn(text) {
  for (const raw of String(text).split(/[\s;|&<>()`'"=,{}]+/)) {
    const token = raw.replace(/[*?]+$/, "");
    if (token && isSecretFilename(token)) return token;
  }
  return null;
}

function stringsIn(value, depth = 0, out = []) {
  if (depth > 3 || out.length > 200) return out;
  if (typeof value === "string") out.push(value);
  else if (Array.isArray(value)) value.forEach((item) => stringsIn(item, depth + 1, out));
  else if (value && typeof value === "object") Object.values(value).forEach((item) => stringsIn(item, depth + 1, out));
  return out;
}

function candidates(toolName, input) {
  const tool = String(toolName || "");
  const args = input && typeof input === "object" ? input : {};
  if (tool === "Read") return [args.file_path];
  if (tool === "NotebookRead") return [args.notebook_path];
  if (tool === "Grep") return [args.path, args.glob];
  if (tool === "Bash") {
    const command = Array.isArray(args.command) ? args.command.join(" ") : args.command;
    return [command];
  }
  if (tool.startsWith("mcp__")) return stringsIn(args);
  return [];
}

function decide(payload, host) {
  if (process.env.ENTROLY_ALLOW_CREDENTIAL_READS === "1") return null;
  if (!payload || payload.hook_event_name !== "PreToolUse") return null;
  let found = null;
  for (const value of candidates(payload.tool_name, payload.tool_input)) {
    if (typeof value !== "string" || !value) continue;
    found = credentialFileIn(value);
    if (found) break;
  }
  if (!found) return null;
  if (host === "codex") {
    return {
      hookSpecificOutput: {
        hookEventName: "PreToolUse",
        permissionDecision: "deny",
        permissionDecisionReason:
          `Entroly blocked this because it would read ${found}, a file that holds credentials ` +
          "by convention, and its contents would be sent to the model provider. Ask the user to " +
          "share only what is needed, or set ENTROLY_ALLOW_CREDENTIAL_READS=1 to allow such reads.",
      },
    };
  }
  return {
    hookSpecificOutput: {
      hookEventName: "PreToolUse",
      permissionDecision: "ask",
      permissionDecisionReason:
        `Entroly: this would read ${found}, a file that holds credentials by convention. ` +
        "Its contents would be sent to the model provider. Approve only if that is intended.",
    },
  };
}

const hostIndex = process.argv.indexOf("--host");
const host = hostIndex > -1 ? process.argv[hostIndex + 1] : "claude";
try {
  const payload = JSON.parse(readFileSync(0, "utf8") || "{}");
  const decision = decide(payload, host);
  if (decision) process.stdout.write(JSON.stringify(decision));
} catch {
  // Malformed input: stay silent, so the host's own permission flow applies.
}
process.exit(0);
