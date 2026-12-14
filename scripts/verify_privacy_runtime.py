"""Scoped Linux synthetic privacy canary. A clean result is not certification.

Run in an isolated network namespace. Trace attempted (including denied)
file mutations, network operations and subprocess executions across threads.
No raw trace or child output is published.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OPEN = {"open", "openat", "openat2"}
MUTATION = {
    "creat", "mkdir", "mkdirat", "rmdir", "unlink", "unlinkat", "rename",
    "renameat", "renameat2", "link", "linkat", "symlink", "symlinkat",
    "truncate", "ftruncate", "chmod", "fchmod", "fchmodat", "fchmodat2",
    "chown", "fchown", "lchown", "fchownat", "mknod", "mknodat",
    "utime", "utimes", "utimensat", "futimesat", "setxattr", "lsetxattr",
    "fsetxattr", "removexattr", "lremovexattr", "fremovexattr",
    "mount", "umount2", "pivot_root",
}
NETWORK = {"connect", "bind", "listen", "accept", "accept4", "sendto", "sendmsg", "sendmmsg"}
WRITE_FLAGS = re.compile(r"\b(?:O_WRONLY|O_RDWR|O_CREAT|O_TRUNC|O_APPEND|O_TMPFILE)\b")
CALL = re.compile(r"^(?:\d+\s+)?(?:([a-zA-Z0-9_]+)\(|<\.\.\. ([a-zA-Z0-9_]+) resumed>)")


def violations(lines: list[str]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    exec_seen = False
    for line in lines:
        match = CALL.match(line.strip())
        if not match:
            continue
        name = match.group(1) or match.group(2)
        if name in MUTATION or (name in OPEN and WRITE_FLAGS.search(line)):
            counts["filesystem_mutation"] += 1
        if name in NETWORK or (name == "socket" and re.search(r"\bAF_(?!UNIX\b|LOCAL\b)[A-Z0-9_]+", line)):
            counts["network_attempt"] += 1
        if name.startswith("io_uring_"):
            counts["uninspected_async_io"] += 1
        if name in {"execve", "execveat"} and match.group(1):
            if exec_seen:
                counts["additional_process_execution"] += 1
            exec_seen = True
    if not exec_seen:
        counts["missing_execution_trace"] += 1
    return dict(counts)


PYTHON = """
from pathlib import Path
from entroly.config import EntrolyConfig
from entroly.engine import EntrolyEngine
from entroly.relate.counterfactual import make_counterfactual
from entroly.value_tracker import get_tracker

assert make_counterfactual('feature enabled') == 'feature not enabled'
cfg = EntrolyConfig(checkpoint_dir=Path('never-created'), use_persistent_index=True)
a = EntrolyEngine(cfg)
assert a._use_rust, 'native engine required for this probe'
assert a._rust.fragment_count() == 0
a.ingest_fragment('synthetic alpha evidence', source='file:alpha.py', token_count=8)
a.optimize_context(token_budget=64, query='alpha evidence')
b = EntrolyEngine(cfg)
assert b._rust.fragment_count() == 0
assert a.persist_index()['status'] == 'disabled'
assert a.resume()['status'] == 'disabled'
assert get_tracker().get_value_receipt()['measurement_available'] is False
"""

NODE = """
const assert = require('node:assert/strict');
const root = process.argv[1];
const { WasmEntrolyEngine } = require(root + '/entroly-wasm/pkg/entroly_wasm');
const { VaultObserver } = require(root + '/entroly-wasm/js/vault_observer');
const { profileForQuery } = require(root + '/entroly-wasm/js/autotune');
const a = new WasmEntrolyEngine();
assert.equal(a.fragment_count(), 0);
a.ingest('synthetic alpha evidence', 'file:alpha.js', 8, false);
a.optimize(64, 'alpha evidence');
const b = new WasmEntrolyEngine();
assert.equal(b.fragment_count(), 0);
assert.equal(new VaultObserver().stats().measurement_available, false);
assert.equal(profileForQuery('fix synthetic bug').confidence, 0);
"""


# Node 22.19's libuv always requests a 256-entry control ring for
# epoll batching, even with UV_USE_IO_URING=0. For the restricted probe
# force kernel-unavailable semantics at setup, before any ring can exist.
# Keep the generic parser strict, including for ordinary denied attempts.
_BLOCKED_CONTROL_RING = re.compile(
    r"^io_uring_setup\(256, [^\n]*\)\s+= -1 ENOSYS [^\n]*\(INJECTED\)$"
)


def inspect_trace(lines: list[str], *, restrict_node: bool) -> tuple[dict[str, int], int]:
    blocked = 0
    inspected = []
    for line in lines:
        if restrict_node and _BLOCKED_CONTROL_RING.fullmatch(line.strip()):
            blocked += 1
        else:
            inspected.append(line)
    findings = violations(inspected)
    if restrict_node and not blocked:
        findings["missing_control_ring_denial"] = 1
    return findings, blocked


def run_probe(name: str, argv: list[str]) -> dict:
    with tempfile.TemporaryDirectory(prefix="entroly-synthetic-privacy-") as temp:
        base = Path(temp)
        home = base / "home"
        home.mkdir()
        trace = base / "trace"
        env = {
            "PATH": os.environ["PATH"], "HOME": str(home), "TMPDIR": str(home),
            "LANG": "C.UTF-8", "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1",
            "ENTROLY_DIR": str(home / "never-created"),
            "XDG_CACHE_HOME": str(home / "cache"), "XDG_CONFIG_HOME": str(home / "config"),
        }
        restrict_node = name == "node"
        options = ["-e", "inject=io_uring_setup:error=ENOSYS"] if restrict_node else []
        # Separate threads prevent unfinished/resumed lines from hiding
        # arguments. Combine them before checking the total exec count.
        proc = subprocess.run(
            ["strace", "-ff", *options, "-qq", "-s", "256", "-o", str(trace),
             "-e", "trace=%file,%network,%process,ftruncate,fchmod,fchown,fsetxattr,fremovexattr,io_uring_setup,io_uring_enter,io_uring_register",
             *argv],
            env=env, cwd=home, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=90, check=False,
        )
        lines = []
        for part in base.glob("trace.*"):
            lines.extend(part.read_text(encoding="utf-8", errors="replace").splitlines())
        findings, blocked = inspect_trace(lines, restrict_node=restrict_node)
        if any(home.iterdir()):
            findings["synthetic_workspace_changed"] = 1
        return {"probe": name, "io_profile": "no_control_ring" if restrict_node else "default",
                "blocked_control_ring_setups": blocked,
                "exit_code": proc.returncode, "violations": findings,
                "passed": proc.returncode == 0 and not findings}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", choices=("python", "node"), required=True)
    parser.add_argument("--baseline-netns", required=True)
    args = parser.parse_args()
    if sys.platform != "linux" or not shutil.which("strace"):
        raise SystemExit("Linux strace is required; no silent skip")
    if os.readlink("/proc/self/ns/net") == args.baseline_netns:
        raise SystemExit("Runtime probe requires a separate network namespace")
    # Positive control: verify that the live tracer detects a synthetic file
    # mutation and a loopback connection attempt even if the kernel denies it.
    control = run_probe("positive-control", [sys.executable, "-B", "-c",
        "import socket; from pathlib import Path; "
        "Path('synthetic-control').write_text('fixture'); "
        "s = socket.socket(); s.connect_ex(('127.0.0.1', 9)); s.close()"])
    required = {"filesystem_mutation", "network_attempt", "synthetic_workspace_changed"}
    if control["exit_code"] != 0 or not required.issubset(control["violations"]):
        print(json.dumps({"control": control, "passed": False}, sort_keys=True))
        return 1
    argv = [sys.executable, "-B", "-c", PYTHON] if args.runtime == "python" else [
        "node", "-e", NODE, str(ROOT)]
    result = run_probe(args.runtime, argv)
    print(json.dumps({"control_detected": True, **result}, sort_keys=True))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
