from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from entroly.repository_intelligence import RepositoryIntelligenceService
from entroly.repository_intelligence.verified_context import verify_context_commitment
from entroly.work_context_snapshot_store import WorkContextSnapshotError, WorkContextSnapshotStore
from entroly.work_graph_store import WorkGraphStore

entroly_core = pytest.importorskip(
    "entroly_core",
    reason="cross-runtime snapshot parity requires the exact-head native verifier",
)
verified_context_snapshot_verify_bytes = getattr(
    entroly_core, "verified_context_snapshot_verify_bytes", None
)
if verified_context_snapshot_verify_bytes is None:
    pytest.skip(
        "installed native module lacks context snapshot verification",
        allow_module_level=True,
    )


NODE = shutil.which("node")
ROOT = Path(__file__).resolve().parents[1]
WASM_BINDING = ROOT / "entroly-wasm" / "pkg" / "entroly_wasm.js"


def _write(root: Path, path: str, text: str) -> None:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


@pytest.mark.skipif(
    NODE is None or not WASM_BINDING.is_file(),
    reason="Node.js and the exact-head WASM build are required for parity",
)
def test_python_node_context_snapshot_bytes_without_storage(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _write(
        repo,
        "src/parity.py",
        "def unicode_parity(value):\n"
        "    label = 'snowman ☃'\n"
        "    return f'{label}:{value}'\n",
    )
    _write(
        repo,
        "src/caller.py",
        "from src.parity import unicode_parity\n\n"
        "def call_parity(value):\n"
        "    return unicode_parity(value)\n",
    )

    service = RepositoryIntelligenceService(repo)
    index, _digest, _generation = service._snapshot()
    target = next(symbol for symbol in index.symbols.values() if symbol.name == "unicode_parity")
    payload = service.context(
        "unrelated request",
        token_budget=512,
        max_hops=1,
        proposal_scores=[{"symbol_id": target.symbol_id, "score": 1.0}],
        proposal_provider="cross-runtime-parity",
    )
    assert verify_context_commitment(payload)

    repo_id = "repo:context-snapshot-cross-runtime"
    py_root = tmp_path / "python-state"
    node_root = tmp_path / "node-state"
    py_store = WorkContextSnapshotStore(WorkGraphStore(repo_id, root=py_root))
    digest = payload["receipt"]["context_sha256"]
    token = py_store.token_for_commitment(digest)
    raw = py_store._canonical_bytes(py_store._stable_payload(payload))
    with pytest.raises(WorkContextSnapshotError, match="removed"):
        py_store.put_json(payload)
    with pytest.raises(WorkContextSnapshotError, match="removed"):
        py_store.get_json(token)
    assert not py_root.exists()

    # These two bytes prove the parity path cannot rely on JS object
    # reserialisation: ensure_ascii emits Unicode escapes, while Python keeps a
    # float that JSON.parse/stringify would collapse from 1.0 to 1.
    assert b"\\u2603" in raw
    assert b'"score":1.0' in raw
    assert raw == raw.decode("ascii").encode("ascii")

    # The PyO3 binding must expose the exact same Rust verifier used by WASM.
    assert verified_context_snapshot_verify_bytes(raw, digest) == digest
    tampered_for_python = bytearray(raw)
    marker_offset = tampered_for_python.index(b"snowman")
    tampered_for_python[marker_offset] = ord("S")
    with pytest.raises(ValueError, match="commitment is invalid"):
        verified_context_snapshot_verify_bytes(bytes(tampered_for_python), digest)

    root = ROOT
    node_module = root / "entroly-wasm" / "js" / "work_context_snapshot_store.js"
    graph_module = root / "entroly-wasm" / "js" / "work_graph_store.js"
    script = r"""
const fs = require('fs');
const path = require('path');
const { WorkGraphStore } = require(process.argv[1]);
const {
  WorkContextSnapshotError,
  WorkContextSnapshotStore,
  verifyCanonicalSnapshotBytes,
} = require(process.argv[2]);
const { verifiedContextSnapshotVerifyBytes } = require(
  path.join(process.cwd(), 'pkg', 'entroly_wasm'),
);

const targetRoot = process.argv[3];
const repoId = process.argv[4];
const expected = process.argv[5];
const raw = fs.readFileSync(0);
if (verifiedContextSnapshotVerifyBytes(raw, expected) !== expected) {
  throw new Error('raw WASM verifier returned a different commitment');
}
const verified = verifyCanonicalSnapshotBytes(raw, expected);
const store = new WorkContextSnapshotStore(new WorkGraphStore(repoId, { root: targetRoot }));
const token = WorkContextSnapshotStore.tokenForCommitment(expected);
for (const operation of [
  () => store.putCanonicalBytes(raw, expected),
  () => store.getCanonicalBytes(token),
  () => store.getJSON(token),
]) {
  let rejected = false;
  try { operation(); }
  catch (error) {
    rejected = error instanceof WorkContextSnapshotError && /removed/.test(error.message);
  }
  if (!rejected) throw new Error('retired storage operation did not reject');
}
if (fs.existsSync(targetRoot)) throw new Error('snapshot state directory created');
if (!raw.equals(verified.bytes)) throw new Error('Node changed canonical snapshot bytes');

const tampered = Buffer.from(raw);
const marker = Buffer.from('snowman \\u2603', 'ascii');
const offset = tampered.indexOf(marker);
if (offset < 0) throw new Error('Unicode parity marker missing');
tampered[offset] = tampered[offset] === 0x73 ? 0x74 : 0x73;
let rawWasmTamperRejected = false;
try { verifiedContextSnapshotVerifyBytes(tampered, expected); }
catch (_) { rawWasmTamperRejected = true; }
if (!rawWasmTamperRejected) throw new Error('raw WASM verifier accepted tampered snapshot');

let tamperRejected = false;
try { verifyCanonicalSnapshotBytes(tampered, expected); }
catch (error) { tamperRejected = error instanceof WorkContextSnapshotError; }
if (!tamperRejected) throw new Error('tampered snapshot was accepted');

let rewriteRejected = false;
try { verifyCanonicalSnapshotBytes(Buffer.concat([raw, Buffer.from(' ')]), expected); }
catch (error) { rewriteRejected = error instanceof WorkContextSnapshotError; }
if (!rewriteRejected) throw new Error('noncanonical rewrite was accepted');

process.stdout.write(JSON.stringify({
  token,
  commitment: verified.commitment,
  sha256: require('crypto').createHash('sha256').update(verified.bytes).digest('hex'),
}));
"""
    completed = subprocess.run(
        [
            str(NODE),
            "-e",
            script,
            str(graph_module),
            str(node_module),
            str(node_root),
            repo_id,
            digest,
        ],
        cwd=root / "entroly-wasm",
        input=raw.decode("ascii"),
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        pytest.fail(f"Node snapshot parity failed:\n{completed.stdout}\n{completed.stderr}")
    result = json.loads(completed.stdout)
    assert result["token"] == token
    assert result["commitment"] == digest
    assert result["sha256"] == hashlib.sha256(raw).hexdigest()

    # No historical snapshot exists on either runtime. The original explicit
    # bytes remain verifiable without either store.
    assert not py_root.exists()
    assert not node_root.exists()
    assert verified_context_snapshot_verify_bytes(raw, digest) == digest
    assert verify_context_commitment(json.loads(raw))
