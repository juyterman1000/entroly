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

// --- Shell commands -------------------------------------------------------
//
// A command names many files it never reads: `echo .env >> .gitignore`,
// `cp .env.example .env`, `git commit -m "remove leaked credentials"`,
// `grep -rn TODO --exclude=.env .`, `openssl genrsa -out server.key`. Codex
// turns every match into a hard deny, so a command is split into simple
// commands and only the words that can be read are checked. Anything the
// splitter does not understand (command or process substitution, heredocs)
// falls back to checking every word, which may ask needlessly but never misses.

const SHELLS = new Set(["sh", "bash", "zsh", "dash", "ksh", "fish", "eval", "ssh", "su"]);
// Commands whose file arguments are written, created, removed or only printed.
const NO_READ = new Set([
  "echo", "printf", "touch", "mkdir", "rm", "rmdir", "chmod", "chown", "chgrp", "tee",
  "test", "[",
]);
const GIT_NO_READ = new Set(["add", "rm", "mv", "check-ignore", "ls-files", "status", "commit"]);
const COPY_LIKE = new Set(["cp", "mv", "install", "ln"]);
// Flags whose value is a file the command writes, or a name it leaves out.
const VALUE_FLAGS = new Set([
  "--exclude", "--exclude-dir", "--exclude-from", "--ignore", "--ignore-file", "--output",
  "-out", "-keyout",
]);
const OUTPUT_O = new Set(["curl", "wget", "openssl", "ssh-keygen", "gcc", "g++", "cc", "clang", "go", "sort"]);

function basename(word) {
  const parts = String(word).split("/");
  return parts[parts.length - 1];
}

// Quote-aware split into simple commands. Each word is
// { text, spaced } where `spaced` marks a quoted word holding whitespace,
// and redirections become { redirect: "in" | "out" } markers.
// Returns null when the text uses syntax this splitter does not follow.
function splitShell(text) {
  if (/\$\(|`|<\(|>\(|<</.test(text)) return null;
  const commands = [];
  let words = [];
  let word = "";
  let quoted = false;
  let started = false;
  const endWord = () => {
    if (started) words.push({ text: word, spaced: quoted && /\s/.test(word) });
    word = ""; quoted = false; started = false;
  };
  const endCommand = () => {
    endWord();
    if (words.length) commands.push(words);
    words = [];
  };
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (ch === "'") {
      const close = text.indexOf("'", i + 1);
      if (close < 0) return null;
      word += text.slice(i + 1, close); quoted = true; started = true; i = close;
    } else if (ch === '"') {
      let j = i + 1;
      for (; j < text.length && text[j] !== '"'; j += 1) {
        if (text[j] === "\\" && j + 1 < text.length) { j += 1; word += text[j]; } else word += text[j];
      }
      if (j >= text.length) return null;
      quoted = true; started = true; i = j;
    } else if (ch === "\\" && i + 1 < text.length) {
      i += 1;
      if (text[i] !== "\n") { word += text[i]; started = true; }
    } else if (ch === " " || ch === "\t") {
      endWord();
    } else if (ch === "\n" || ch === ";" || ch === "|" || ch === "(" || ch === ")") {
      endCommand();
    } else if (ch === "&") {
      if (text[i + 1] === ">") { // &> and &>> write
        endWord(); words.push({ redirect: "out" }); i += text[i + 2] === ">" ? 2 : 1;
      } else endCommand();
    } else if (ch === ">" || ch === "<") {
      // A file-descriptor number right before the operator belongs to it.
      if (/^[0-9]+$/.test(word) && !quoted) { word = ""; started = false; }
      endWord();
      if (ch === "<") words.push({ redirect: "in" });
      else {
        words.push({ redirect: "out" });
        if (text[i + 1] === ">") i += 1;
        if (text[i + 1] === "&") { // >&2 duplicates a descriptor, no file
          i += 1; words.pop();
          while (i + 1 < text.length && /[0-9-]/.test(text[i + 1])) i += 1;
        }
      }
    } else {
      word += ch; started = true;
    }
  }
  endCommand();
  return commands;
}

// Words of one simple command that may be opened for reading.
function readWords(words) {
  const out = [];
  const args = [];
  let skipNext = false;
  for (let i = 0; i < words.length; i += 1) {
    const item = words[i];
    if (item.redirect) {
      const target = words[i + 1];
      if (target && !target.redirect) {
        if (item.redirect === "in") out.push(target);
        i += 1;
      }
      continue;
    }
    if (skipNext) { skipNext = false; continue; }
    args.push(item);
  }
  // Leading NAME=value assignments are environment, not the command.
  while (args.length && /^[A-Za-z_][A-Za-z0-9_]*=/.test(args[0].text) && !args[0].spaced) args.shift();
  while (args.length && (args[0].text === "sudo" || args[0].text === "env" || args[0].text === "command"
         || args[0].text === "exec" || args[0].text === "nohup" || args[0].text === "time")) args.shift();
  if (!args.length) return out;
  const command = basename(args[0].text);
  const rest = args.slice(1);
  if (NO_READ.has(command)) return out;
  if (command === "git") {
    const sub = rest.find((w) => !w.text.startsWith("-"));
    if (sub && GIT_NO_READ.has(sub.text)) return out;
  }
  // `bash -c "..."`, `docker exec app sh -c "..."`: the quoted script is a command too.
  const shell = SHELLS.has(command) || rest.some((w) => !w.spaced && SHELLS.has(basename(w.text)));
  const operands = [];
  for (let i = 0; i < rest.length; i += 1) {
    const w = rest[i];
    const t = w.text;
    const eq = t.indexOf("=");
    const flag = eq > 0 ? t.slice(0, eq) : t;
    if (t.startsWith("-") && VALUE_FLAGS.has(flag)) {
      if (eq < 0) i += 1;
      continue;
    }
    if (OUTPUT_O.has(command) && (t === "-o" || t === "-O")) { i += 1; continue; }
    if (t.startsWith("!")) continue; // a negated glob leaves the file out
    if (t.startsWith("--glob=!") || t.startsWith("-g!")) continue;
    if (shell && w.spaced) {
      const inner = splitShell(t);
      if (inner === null) out.push({ text: t, spaced: false, whole: true });
      else inner.forEach((c) => out.push(...readWords(c)));
      continue;
    }
    operands.push(w);
  }
  if (COPY_LIKE.has(command)) {
    const files = operands.filter((w) => !w.text.startsWith("-"));
    files.pop(); // the destination is written, not read
    return out.concat(files);
  }
  return out.concat(operands);
}

// Words that may be read by a shell command, as given by the host: a string,
// or (Codex) an argv array.
function shellReadTokens(command) {
  if (Array.isArray(command)) {
    const words = command.map((part) => ({ text: String(part), spaced: /\s/.test(String(part)) }));
    if (words.length && SHELLS.has(basename(words[0].text))) {
      const script = words.slice(1).find((w) => !/^-/.test(w.text));
      if (script) return shellReadTokens(script.text);
    }
    return readWords(words);
  }
  const text = String(command ?? "");
  const commands = splitShell(text);
  if (commands === null) return [{ text, spaced: false, whole: true }];
  return commands.flatMap(readWords);
}

function credentialInShell(command) {
  for (const word of shellReadTokens(command)) {
    // A quoted phrase is one word (a message, a pattern), but it may be a path
    // with spaces in it, so only its own name is checked.
    const found = word.spaced && !word.whole ? credentialFileIn(basename(word.text).includes(" ") ? "" : word.text)
      : credentialFileIn(word.text);
    if (found) return found;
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
  if (tool === "Bash") return [{ shell: args.command }];
  if (tool.startsWith("mcp__")) return stringsIn(args);
  return [];
}

function decide(payload, host) {
  if (process.env.ENTROLY_ALLOW_CREDENTIAL_READS === "1") return null;
  if (!payload || payload.hook_event_name !== "PreToolUse") return null;
  let found = null;
  for (const value of candidates(payload.tool_name, payload.tool_input)) {
    if (value && typeof value === "object" && "shell" in value) found = credentialInShell(value.shell);
    else if (typeof value === "string" && value) found = credentialFileIn(value);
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
