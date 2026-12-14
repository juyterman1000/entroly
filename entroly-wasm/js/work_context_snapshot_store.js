'use strict';
// Retired snapshot storage; explicit native byte verification remains.
const { verifiedContextSnapshotVerifyBytes } = require('../pkg/entroly_wasm');
const { WorkGraphStateError, WorkGraphStore } = require('./work_graph_store');

const CONTEXT_SNAPSHOT_TOKEN_PREFIX = 'wctx1.';
const DEFAULT_MAX_CONTEXT_BYTES = 512 * 1024;
const DEFAULT_MAX_SNAPSHOTS = 8192;
const DEFAULT_MAX_TOTAL_BYTES = 256 * 1024 * 1024;
const DIGEST_RE = /^[0-9a-f]{64}$/;

class WorkContextSnapshotError extends WorkGraphStateError {}

function positiveInteger(value, name, minimum = 1) {
  if (!Number.isSafeInteger(value) || value < minimum) {
    throw new WorkContextSnapshotError(`${name} must be a safe integer >= ${minimum}`);
  }
  return value;
}

function asBuffer(value) {
  if (Buffer.isBuffer(value)) return Buffer.from(value);
  if (value instanceof Uint8Array) return Buffer.from(value);
  if (typeof value === 'string') return Buffer.from(value, 'utf8');
  throw new WorkContextSnapshotError('context snapshot must be bytes or UTF-8 text');
}

/**
 * Verify exact snapshot bytes through the Rust semantic kernel.
 *
 * The byte stream is intentionally not normalized or reserialized before
 * verification. Python v1 commits its compact ensure-ASCII representation and
 * valid number lexemes such as `1.0` must survive a Python -> Node -> Python
 * handoff byte-for-byte.
 */
function verifyCanonicalSnapshotBytes(
  value,
  expectedCommitment,
  maxBytes = DEFAULT_MAX_CONTEXT_BYTES,
) {
  const bytes = asBuffer(value);
  positiveInteger(maxBytes, 'maxBytes', 1024);
  if (bytes.length > maxBytes) {
    throw new WorkContextSnapshotError(`context snapshot exceeds ${maxBytes} bytes`);
  }
  const expected = String(expectedCommitment || '');
  try {
    const commitment = verifiedContextSnapshotVerifyBytes(bytes, expected);
    // Parsing is presentation only and happens after Rust has accepted the exact
    // bytes. The parsed object is never reserialized for commitment verification.
    const payload = JSON.parse(bytes.toString('ascii'));
    return { payload, commitment, bytes };
  } catch (error) {
    if (error instanceof WorkContextSnapshotError) throw error;
    const detail = error && error.message ? error.message : String(error);
    throw new WorkContextSnapshotError(detail);
  }
}

class WorkContextSnapshotStore {
  constructor() { Object.freeze(this); }

  static tokenForCommitment(commitment) {
    const digest = String(commitment || '');
    if (!DIGEST_RE.test(digest)) {
      throw new WorkContextSnapshotError('context commitment is not a sha256 digest');
    }
    return CONTEXT_SNAPSHOT_TOKEN_PREFIX + digest;
  }

  static digestFromToken(token) {
    const value = String(token || '');
    if (!value.startsWith(CONTEXT_SNAPSHOT_TOKEN_PREFIX)) {
      throw new WorkContextSnapshotError('unsupported context snapshot token');
    }
    const digest = value.slice(CONTEXT_SNAPSHOT_TOKEN_PREFIX.length);
    if (!DIGEST_RE.test(digest)) {
      throw new WorkContextSnapshotError('context snapshot token has an invalid digest');
    }
    return digest;
  }

  putCanonicalBytes() { throw new WorkContextSnapshotError('Historical context snapshot storage has been removed'); }
  getCanonicalBytes() { throw new WorkContextSnapshotError('Historical context snapshot storage has been removed'); }
  getJSON() { throw new WorkContextSnapshotError('Historical context snapshot storage has been removed'); }
}

module.exports = {
  CONTEXT_SNAPSHOT_TOKEN_PREFIX,
  DEFAULT_MAX_CONTEXT_BYTES,
  DEFAULT_MAX_SNAPSHOTS,
  DEFAULT_MAX_TOTAL_BYTES,
  WorkContextSnapshotError,
  WorkContextSnapshotStore,
  verifyCanonicalSnapshotBytes,
};
