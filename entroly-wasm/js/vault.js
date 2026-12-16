'use strict';
// Explicit formatting and path containment helpers; no vault storage.
const fs = require('fs');
const path = require('path');
const { randomUUID } = require('crypto');

const VAULT_DIRS = ['beliefs', 'verification', 'actions', 'evolution', 'media'];
const SOURCE_EXTS = new Set(['.py', '.rs', '.ts', '.js', '.tsx', '.jsx', '.go', '.java', '.c', '.cpp', '.h', '.hpp', '.cs', '.rb', '.swift', '.kt']);

function safeFilename(s) {
  let safe = s.trim().toLowerCase().replace(/[^\w\-.]/g, '_').replace(/_+/g, '_').replace(/^_|_$/g, '');
  return (safe || 'untitled').slice(0, 80);
}

function nowISO() { return new Date().toISOString(); }
function timestamp() { return new Date().toISOString().replace(/[-:]/g, '').replace(/\.\d+Z/, ''); }

function resolveFileWithin(root, candidate) {
  try {
    const realRoot = fs.realpathSync(root);
    const resolved = fs.realpathSync(candidate);
    const relative = path.relative(realRoot, resolved);
    if (relative === '' || relative === '..' || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative)) return null;
    return fs.statSync(resolved).isFile() ? resolved : null;
  } catch {
    return null;
  }
}

function resolveOutputWithin(root, candidate) {
  try {
    const realRoot = fs.realpathSync(root);
    const parent = fs.realpathSync(path.dirname(candidate));
    const relative = path.relative(realRoot, parent);
    if (relative === '..' || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative)) return null;
    if (!fs.existsSync(candidate)) return candidate;
    return resolveFileWithin(realRoot, candidate);
  } catch {
    return null;
  }
}

function parseFrontmatter(content) {
  if (!content.startsWith('---')) return null;
  const end = content.indexOf('---', 3);
  if (end < 0) return null;
  const fm = {};
  for (const line of content.slice(3, end).trim().split('\n')) {
    if (line.trim().startsWith('-')) continue;
    const idx = line.indexOf(':');
    if (idx < 0) continue;
    const key = line.slice(0, idx).trim();
    const val = line.slice(idx + 1).trim();
    if (key && val) fm[key] = val;
  }
  return Object.keys(fm).length ? fm : null;
}

function extractSources(content) {
  if (!content.startsWith('---')) return [];
  const end = content.indexOf('---', 3);
  if (end < 0) return [];
  const lines = content.slice(3, end).trim().split('\n');
  const sources = [];
  let inSources = false;
  for (const line of lines) {
    const t = line.trim();
    if (t.startsWith('sources:')) { inSources = true; continue; }
    if (inSources) {
      if (t.startsWith('- ')) { sources.push(t.slice(2).trim()); continue; }
      if (t && !t.startsWith('-')) break;
    }
  }
  return sources;
}

function extractBody(content) {
  if (!content.startsWith('---')) return content;
  const end = content.indexOf('---', 3);
  if (end < 0) return content;
  return content.slice(end + 3).trim();
}

function beliefToMarkdown(b) {
  const srcs = (b.sources && b.sources.length) ? b.sources.map(s => `  - ${s}`).join('\n') : '  - unknown';
  const derived = (b.derived_from && b.derived_from.length) ? b.derived_from.map(d => `  - ${d}`).join('\n') : '  - system';
  return `---\nclaim_id: ${b.claim_id}\nentity: ${b.entity}\nstatus: ${b.status}\nconfidence: ${b.confidence}\nsources:\n${srcs}\nlast_checked: ${b.last_checked}\nderived_from:\n${derived}\n---\n\n# ${b.title || b.entity}\n\n${b.body}\n`;
}

class VaultManager {
  constructor() { Object.freeze(this); }
  ensureStructure() { return {status: 'removed', created: []}; }
  writeBelief() { throw new Error('Vault storage has been removed'); }
  writeVerification() { throw new Error('Vault storage has been removed'); }
  writeAction() { throw new Error('Vault storage has been removed'); }
  readBelief() { return null; }
  listBeliefs() { return []; }
  coverageIndex() {
    return {status: 'removed', measurement_available: false, total_beliefs: 0,
      verified: 0, stale: 0, inferred: 0, average_confidence: 0, entities: []};
  }
  markBeliefsStaleForFiles() {
    return {status: 'removed', updated_entities: [], updated_files: [], already_stale: []};
  }
}

module.exports = {
  VaultManager, safeFilename, parseFrontmatter, extractSources, extractBody,
  beliefToMarkdown, nowISO, timestamp, SOURCE_EXTS, resolveFileWithin, resolveOutputWithin,
};
