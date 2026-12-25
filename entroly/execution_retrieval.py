"""Two-tier execution-guided retrieval topology and traceback/coverage parsers.

Tier 1 (Attested Host Execution):
  Records low-overhead runtime import edges, co-executed project modules,
  executed function spans, and unhandled exception frames from host-executed
  verification runs. Persists only 32-byte BLAKE2b-keyed node digests and
  keyed content stamps—never raw file paths, symbols, or source excerpts.

Tier 2 (Passive Diagnostic & Coverage Overlay):
  Parses multi-language stack traces, test failure summaries, and read-only
  ``.coverage`` / ``coverage.json`` artifacts into an expiring in-memory
  overlay that rescues omitted runtime files and focuses excerpts on failing
  lines. Passive reports never establish durable execution edges.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import sqlite3
import tempfile
import threading
import time
from typing import Any

from .local_file_lock import exclusive_file_lock
from .path_safety import resolve_file_within_resolved
from .work_graph_path_policy import ORDINARY, classify

SCHEMA = "entroly.execution-topology.v1"
MAX_TEXT_SCAN = 256 * 1024
MAX_COVERAGE_BYTES = 8 * 1024 * 1024
MAX_DURABLE_NODES = 512
MAX_EDGES_PER_NODE = 64
MAX_EPHEMERAL_SCOPES = 32
EPHEMERAL_TTL_S = 1800.0
MAX_SOURCE_HASH_BYTES = 512 * 1024

# Python: File "path/to/mod.py", line 42, in func_name
_PY_FRAME_RE = re.compile(
    r'File\s+"([^"\r\n]{1,512})",\s+line\s+(\d+)(?:,\s+in\s+([A-Za-z_][A-Za-z0-9_<>]*))?'
)
# Python pytest / compiler colon location: path/to/file.py:42: AssertionError
_COLON_DIAG_RE = re.compile(
    r"(?:^|[\s(])([A-Za-z0-9_./\\:-]{1,512}\.(?:py|rs|ts|tsx|js|jsx|go)):(\d+)(?::\d+)?(?=[):\s]|$)",
    re.MULTILINE,
)
# Rust diagnostic arrow: --> src/engine.rs:51:9
_RUST_ARROW_RE = re.compile(
    r"-->\s+([^\s:\r\n]{1,512}\.rs):(\d+)(?::\d+)?"
)
# JS/TS/V8 stack frame: at verifyToken (src/auth.ts:33:12)
_JS_FRAME_RE = re.compile(
    r"\bat\s+(?:([A-Za-z_$][A-Za-z0-9_$.<>]*)\s+\()?([^\s():\r\n]{1,512}\.(?:ts|tsx|js|jsx|mjs|cjs)):(\d+)(?::\d+)?\)?"
)
# Pytest summary: FAILED tests/test_x.py::TestCls::test_fn
_PYTEST_FAILED_RE = re.compile(
    r"^FAILED\s+([^\s:\r\n]{1,512}\.py)(?:::([A-Za-z_][A-Za-z0-9_]*))?(?:::([A-Za-z_][A-Za-z0-9_]*))?",
    re.MULTILINE,
)
# Missing Python module: ModuleNotFoundError / ImportError: No module named 'pkg.sub'
_PY_MISSING_MOD_RE = re.compile(
    r"(?:ModuleNotFoundError|ImportError):\s+No module named ['\"]([A-Za-z_][A-Za-z0-9_.]*)['\"]"
)


@dataclass(frozen=True)
class ExecutionFrame:
    """One containment-verified, ordinary in-repo execution or failure locus."""

    path: str
    lineno: int | None
    symbol: str
    weight: float
    kind: str  # "traceback" | "diagnostic" | "import_error" | "coverage" | "runtime"


def _is_test_path(rel_path: str) -> bool:
    parts = rel_path.lower().split("/")
    base = parts[-1]
    return (
        "tests" in parts[:-1]
        or "test" in parts[:-1]
        or base.startswith("test_")
        or base.endswith(("_test.py", "_test.go", ".test.ts", ".test.js", ".spec.ts", ".spec.js"))
    )


def _safe_repo_relpath(root: Path, raw_candidate: str) -> str | None:
    """Resolve ``raw_candidate`` strictly inside ``root`` and enforce ORDINARY policy."""
    cleaned = raw_candidate.strip().strip("'\"")
    if not cleaned or len(cleaned) > 512 or "\x00" in cleaned:
        return None
    normalized = cleaned.replace("\\", "/")
    # Reject explicit parent traversal before filesystem resolution so relative
    # "../outside" references are never reinterpreted.
    if ".." in [seg for seg in normalized.split("/") if seg]:
        return None
    cand = Path(cleaned)
    resolved = resolve_file_within_resolved(root, cand)
    if resolved is None:
        return None
    try:
        rel = resolved.relative_to(root).as_posix()
    except ValueError:
        return None
    if not rel or any(seg.startswith(".") for seg in rel.split("/")):
        return None
    if classify(rel)[0] != ORDINARY:
        return None
    return rel


def _resolve_python_module_in_repo(root: Path, dotted: str) -> str | None:
    parts = [p for p in dotted.strip().split(".") if p]
    if not parts or len(parts) > 12:
        return None
    for idx in range(len(parts), 0, -1):
        prefix = "/".join(parts[:idx])
        for candidate in (f"{prefix}.py", f"{prefix}/__init__.py", f"src/{prefix}.py"):
            rel = _safe_repo_relpath(root, candidate)
            if rel is not None:
                return rel
    return None


def _file_sha256(path: Path) -> str | None:
    try:
        st = path.stat()
        if not path.is_file() or st.st_size > MAX_SOURCE_HASH_BYTES:
            return None
        raw = path.read_bytes()
    except OSError:
        return None
    if len(raw) > MAX_SOURCE_HASH_BYTES:
        return None
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_execution_frames(
    root: str | Path,
    text: str,
    *,
    max_frames: int = 32,
) -> tuple[ExecutionFrame, ...]:
    """Extract containment-verified in-repo frames from stack traces & test logs.

    Frames closer to the innermost project crash site receive higher causal
    weight ($0.55 + 0.45 \\cdot 0.75^d$ for implementation files, $0.65 \\cdot 0.75^d$
    for test wrappers). Sensitive, generated, hidden, and out-of-repo paths are
    dropped unconditionally.
    """
    if not isinstance(text, str) or not text.strip():
        return ()
    root_path = Path(root).resolve()
    bounded = text[:MAX_TEXT_SCAN]

    ordered_stack: list[tuple[str, int | None, str, str]] = []
    aux_hits: list[tuple[str, int | None, str, str]] = []

    for match in _PY_FRAME_RE.finditer(bounded):
        rel = _safe_repo_relpath(root_path, match.group(1))
        if rel is None:
            continue
        lineno = int(match.group(2))
        sym = match.group(3) or ""
        if sym == "<module>":
            sym = ""
        ordered_stack.append((rel, lineno, sym, "traceback"))

    for match in _JS_FRAME_RE.finditer(bounded):
        rel = _safe_repo_relpath(root_path, match.group(2))
        if rel is None:
            continue
        sym = (match.group(1) or "").split(".")[-1]
        ordered_stack.append((rel, int(match.group(3)), sym, "traceback"))

    for match in _RUST_ARROW_RE.finditer(bounded):
        rel = _safe_repo_relpath(root_path, match.group(1))
        if rel is not None:
            aux_hits.append((rel, int(match.group(2)), "", "diagnostic"))

    for match in _PYTEST_FAILED_RE.finditer(bounded):
        rel = _safe_repo_relpath(root_path, match.group(1))
        if rel is not None:
            sym = match.group(3) or match.group(2) or ""
            aux_hits.append((rel, None, sym, "diagnostic"))

    for match in _PY_MISSING_MOD_RE.finditer(bounded):
        rel = _resolve_python_module_in_repo(root_path, match.group(1))
        if rel is not None:
            aux_hits.append((rel, 1, "", "import_error"))

    for match in _COLON_DIAG_RE.finditer(bounded):
        rel = _safe_repo_relpath(root_path, match.group(1))
        if rel is not None:
            aux_hits.append((rel, int(match.group(2)), "", "diagnostic"))

    best_by_path: dict[str, ExecutionFrame] = {}

    # Assign exponential decay from the innermost frame outward.
    impl_depth = 0
    test_depth = 0
    for rel, lineno, sym, kind in reversed(ordered_stack):
        if _is_test_path(rel):
            weight = round(0.65 * (0.75**test_depth), 6)
            test_depth += 1
        else:
            weight = round(0.55 + 0.45 * (0.75**impl_depth), 6)
            impl_depth += 1
        prev = best_by_path.get(rel)
        if prev is None or weight > prev.weight:
            best_by_path[rel] = ExecutionFrame(
                path=rel, lineno=lineno, symbol=sym, weight=weight, kind=kind
            )

    for rel, lineno, sym, kind in aux_hits:
        base_w = 0.82 if kind == "import_error" else (0.52 if _is_test_path(rel) else 0.78)
        prev = best_by_path.get(rel)
        if prev is None:
            best_by_path[rel] = ExecutionFrame(
                path=rel, lineno=lineno, symbol=sym, weight=base_w, kind=kind
            )
        elif (prev.lineno is None and lineno is not None) or (not prev.symbol and sym):
            best_by_path[rel] = ExecutionFrame(
                path=rel,
                lineno=prev.lineno if prev.lineno is not None else lineno,
                symbol=prev.symbol or sym,
                weight=max(prev.weight, base_w),
                kind=prev.kind,
            )

    ranked = sorted(best_by_path.values(), key=lambda f: (-f.weight, f.path))
    return tuple(ranked[: max(1, int(max_frames))])


def _decode_numbits(blob: bytes) -> list[int]:
    lines: list[int] = []
    for byte_idx, byte_val in enumerate(blob[:65536]):
        if byte_val == 0:
            continue
        base = byte_idx * 8
        for bit in range(8):
            if byte_val & (1 << bit):
                line = base + bit
                if line > 0:
                    lines.append(line)
    return lines


def read_coverage_lines(
    root: str | Path,
    *,
    max_bytes: int = MAX_COVERAGE_BYTES,
) -> dict[str, tuple[int, ...]]:
    """Read executed line numbers from on-disk ``.coverage`` or ``coverage.json``."""
    root_path = Path(root).resolve()
    merged: dict[str, set[int]] = {}

    cov_db = root_path / ".coverage"
    try:
        if cov_db.is_file() and not cov_db.is_symlink() and 0 < cov_db.stat().st_size <= max_bytes:
            uri = cov_db.resolve().as_uri() + "?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=0.5)
            try:
                tables = {
                    str(r[0])
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if {"file", "line_bits"} <= tables:
                    rows = conn.execute(
                        "SELECT file.path, line_bits.numbits "
                        "FROM line_bits JOIN file ON file.id = line_bits.file_id "
                        "LIMIT 4096"
                    ).fetchall()
                    for raw_path, blob in rows:
                        if not isinstance(raw_path, str) or not isinstance(blob, (bytes, bytearray, memoryview)):
                            continue
                        rel = _safe_repo_relpath(root_path, raw_path)
                        if rel is None:
                            continue
                        decoded = _decode_numbits(bytes(blob))
                        if decoded:
                            merged.setdefault(rel, set()).update(decoded[:512])
                elif {"file", "arc"} <= tables:
                    rows = conn.execute(
                        "SELECT file.path, arc.fromno, arc.tono "
                        "FROM arc JOIN file ON file.id = arc.file_id "
                        "LIMIT 16384"
                    ).fetchall()
                    for raw_path, fromno, tono in rows:
                        if not isinstance(raw_path, str):
                            continue
                        rel = _safe_repo_relpath(root_path, raw_path)
                        if rel is None:
                            continue
                        bucket = merged.setdefault(rel, set())
                        for ln in (fromno, tono):
                            if isinstance(ln, int) and ln > 0 and len(bucket) < 512:
                                bucket.add(ln)
            finally:
                conn.close()
    except (OSError, sqlite3.Error, ValueError, TypeError):
        pass

    cov_json = root_path / "coverage.json"
    try:
        if cov_json.is_file() and not cov_json.is_symlink() and 0 < cov_json.stat().st_size <= max_bytes:
            payload = json.loads(cov_json.read_text(encoding="utf-8"))
            files_obj = payload.get("files") if isinstance(payload, dict) else None
            if isinstance(files_obj, dict):
                for raw_path, info in list(files_obj.items())[:2048]:
                    if not isinstance(raw_path, str) or not isinstance(info, dict):
                        continue
                    rel = _safe_repo_relpath(root_path, raw_path)
                    if rel is None:
                        continue
                    lines = [
                        int(x)
                        for x in (info.get("executed_lines") or ())[:512]
                        if isinstance(x, int) and not isinstance(x, bool) and x > 0
                    ]
                    if lines:
                        merged.setdefault(rel, set()).update(lines)
    except (OSError, ValueError, TypeError):
        pass

    return {path: tuple(sorted(lines)) for path, lines in sorted(merged.items()) if lines}


def parse_tracer_execution(root: str | Path, trace_dir: str | Path) -> dict[str, Any]:
    """Extract in-repo executed paths, directed import edges, and crash frames from ``evidence_tracer``."""
    root_path = Path(root).resolve()
    tdir = Path(trace_dir)
    executed: set[str] = set()
    raw_imp_edges: list[tuple[str, str, str, int | None]] = []
    module_files: dict[str, str] = {}
    focus_syms: dict[str, set[str]] = {}
    focus_lines: dict[str, set[int]] = {}
    exc_frames: list[ExecutionFrame] = []

    if not tdir.is_dir():
        return {
            "executed_paths": [],
            "runtime_edges": [],
            "focus_spans": {},
            "exception_frames": (),
        }

    total_bytes = 0
    for trace_file in sorted(tdir.glob("trace-*.jsonl")):
        try:
            st = trace_file.stat()
            total_bytes += st.st_size
            if total_bytes > 16 * 1024 * 1024:
                break
            lines = trace_file.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            kind = ev.get("t")
            if kind == "open" and not ev.get("w") and isinstance(ev.get("p"), str):
                rel = _safe_repo_relpath(root_path, ev["p"])
                if rel is not None:
                    executed.add(rel)
            elif kind == "imp_from":
                caller = ev.get("p")
                mod_name = ev.get("m")
                if isinstance(caller, str) and isinstance(mod_name, str):
                    caller_rel = _safe_repo_relpath(root_path, caller)
                    if caller_rel is not None:
                        executed.add(caller_rel)
                        fn = str(ev.get("fn") or "")
                        ln = ev.get("l") if isinstance(ev.get("l"), int) else None
                        raw_imp_edges.append((caller_rel, mod_name, fn, ln))
            elif kind == "fn" and isinstance(ev.get("p"), str):
                rel = _safe_repo_relpath(root_path, ev["p"])
                if rel is not None:
                    executed.add(rel)
                    fn = str(ev.get("fn") or "")
                    if fn and fn != "<module>" and len(focus_syms.setdefault(rel, set())) < 32:
                        focus_syms[rel].add(fn)
                    ln = ev.get("l")
                    if isinstance(ln, int) and ln > 0 and len(focus_lines.setdefault(rel, set())) < 64:
                        focus_lines[rel].add(ln)
            elif kind == "exc" and isinstance(ev.get("frames"), list):
                ordered: list[tuple[str, int | None, str]] = []
                for item in ev["frames"][:32]:
                    if isinstance(item, list) and len(item) >= 3 and isinstance(item[0], str):
                        rel = _safe_repo_relpath(root_path, item[0])
                        if rel is not None:
                            ln = item[1] if isinstance(item[1], int) and item[1] > 0 else None
                            fn = str(item[2] or "")
                            if fn == "<module>":
                                fn = ""
                            ordered.append((rel, ln, fn))
                impl_d = 0
                test_d = 0
                for rel, ln, fn in reversed(ordered):
                    executed.add(rel)
                    if fn:
                        focus_syms.setdefault(rel, set()).add(fn)
                    if ln is not None:
                        focus_lines.setdefault(rel, set()).add(ln)
                    if _is_test_path(rel):
                        w = round(0.65 * (0.75**test_d), 6)
                        test_d += 1
                    else:
                        w = round(0.55 + 0.45 * (0.75**impl_d), 6)
                        impl_d += 1
                    exc_frames.append(
                        ExecutionFrame(path=rel, lineno=ln, symbol=fn, weight=w, kind="traceback")
                    )
            elif kind == "exit" and isinstance(ev.get("modules"), dict):
                for mod_name, mod_path in ev["modules"].items():
                    if isinstance(mod_name, str) and isinstance(mod_path, str):
                        rel = _safe_repo_relpath(root_path, mod_path)
                        if rel is not None:
                            executed.add(rel)
                            module_files[mod_name] = rel

    runtime_edges: set[tuple[str, str]] = set()
    for caller_rel, mod_name, fn, ln in raw_imp_edges:
        callee_rel = module_files.get(mod_name) or _resolve_python_module_in_repo(
            root_path, mod_name
        )
        if callee_rel is not None and callee_rel != caller_rel:
            runtime_edges.add((caller_rel, callee_rel))
            if fn and fn != "<module>":
                focus_syms.setdefault(caller_rel, set()).add(fn)
            if ln is not None and ln > 0:
                focus_lines.setdefault(caller_rel, set()).add(ln)

    best_exc: dict[str, ExecutionFrame] = {}
    for frame in exc_frames:
        prev = best_exc.get(frame.path)
        if prev is None or frame.weight > prev.weight:
            best_exc[frame.path] = frame

    all_focus_paths = set(focus_syms) | set(focus_lines)
    focus_spans = {
        p: (sorted(focus_syms.get(p, set())), sorted(focus_lines.get(p, set())))
        for p in sorted(all_focus_paths)
    }
    return {
        "executed_paths": sorted(executed),
        "runtime_edges": sorted(runtime_edges),
        "focus_spans": focus_spans,
        "exception_frames": tuple(
            sorted(best_exc.values(), key=lambda f: (-f.weight, f.path))
        ),
    }


@dataclass
class _EphemeralEntry:
    created: float
    frames: tuple[ExecutionFrame, ...] = ()
    focus: dict[str, tuple[tuple[str, ...], tuple[int, ...]]] = field(default_factory=dict)


class ExecutionTopology:
    """Two-tier execution memory: ephemeral failure overlay + keyed durable runtime graph."""

    def __init__(
        self,
        root: str | Path,
        directory: str | Path | None = None,
        *,
        key: bytes | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.file = (Path(directory) / "execution-topology-v1.json") if directory else None
        self._lock = threading.RLock()
        self._key = bytes(key) if key is not None else secrets.token_bytes(32)
        if len(self._key) != 32:
            raise ValueError("ExecutionTopology requires a 32-byte secret key")
        self._total_runs = 0
        # node_id -> {"df": int, "stamp": str}
        self._nodes: OrderedDict[str, dict[str, Any]] = OrderedDict()
        # src_id -> {dst_id: {"co": int, "dir": int}}
        self._edges: dict[str, dict[str, dict[str, int]]] = {}
        # Ephemeral failure overlays (in-memory only, never persisted to disk)
        self._ephemeral: OrderedDict[str, _EphemeralEntry] = OrderedDict()
        self._disabled = False
        if self.file is not None and self.file.exists():
            self._load()

    def _id(self, value: Any) -> str:
        encoded = json.dumps(
            value, separators=(",", ":"), sort_keys=True, allow_nan=False
        ).encode("utf-8")
        return hashlib.blake2b(encoded, key=self._key, digest_size=20).hexdigest()

    def _node_key(self, rel_path: str) -> str:
        return self._id(["node", rel_path])

    def _content_stamp(self, rel_path: str) -> str | None:
        sha = _file_sha256(self.root / rel_path)
        if sha is None:
            return None
        return self._id(["stamp", rel_path, sha])[:24]

    def _load(self) -> None:
        assert self.file is not None
        try:
            if self.file.stat().st_size > 1024 * 1024:
                raise ValueError("oversized topology checkpoint")
            raw = json.loads(self.file.read_bytes())
            if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
                raise ValueError("invalid topology schema")
            if "key" in raw:
                loaded_key = bytes.fromhex(raw["key"])
                if len(loaded_key) != 32:
                    raise ValueError("invalid topology key")
                self._key = loaded_key
            total_runs = raw.get("total_runs")
            nodes = raw.get("nodes")
            edges = raw.get("edges")
            if (
                type(total_runs) is not int
                or total_runs < 0
                or not isinstance(nodes, dict)
                or len(nodes) > MAX_DURABLE_NODES
                or not isinstance(edges, dict)
                or len(edges) > MAX_DURABLE_NODES
            ):
                raise ValueError("invalid topology bounds")
            expected = self._id([total_runs, nodes, edges])
            if raw.get("digest") != expected:
                raise ValueError("topology digest mismatch")
            clean_nodes: OrderedDict[str, dict[str, Any]] = OrderedDict()
            for nid, meta in nodes.items():
                if (
                    not isinstance(nid, str)
                    or len(nid) != 40
                    or not isinstance(meta, dict)
                    or type(meta.get("df")) is not int
                    or meta["df"] < 1
                    or not isinstance(meta.get("stamp"), str)
                    or len(meta["stamp"]) != 24
                ):
                    raise ValueError("invalid node record")
                clean_nodes[nid] = {"df": meta["df"], "stamp": meta["stamp"]}
            clean_edges: dict[str, dict[str, dict[str, int]]] = {}
            for src, targets in edges.items():
                if src not in clean_nodes or not isinstance(targets, dict) or len(targets) > MAX_EDGES_PER_NODE:
                    raise ValueError("invalid edge source")
                bucket: dict[str, dict[str, int]] = {}
                for dst, counts in targets.items():
                    if (
                        dst not in clean_nodes
                        or not isinstance(counts, dict)
                        or type(counts.get("co")) is not int
                        or type(counts.get("dir")) is not int
                        or counts["co"] < 0
                        or counts["dir"] < 0
                    ):
                        raise ValueError("invalid edge counts")
                    bucket[dst] = {"co": counts["co"], "dir": counts["dir"]}
                clean_edges[src] = bucket
            self._total_runs = total_runs
            self._nodes = clean_nodes
            self._edges = clean_edges
        except (OSError, ValueError, TypeError, KeyError):
            self._disabled = True

    def _save_locked(self) -> None:
        if self.file is None or self._disabled:
            return
        self.file.parent.mkdir(parents=True, exist_ok=True)
        nodes = dict(self._nodes)
        edges = {
            src: dict(targets)
            for src, targets in self._edges.items()
            if src in nodes and targets
        }
        payload: dict[str, Any] = {
            "schema": SCHEMA,
            "key": self._key.hex(),
            "total_runs": self._total_runs,
            "nodes": nodes,
            "edges": edges,
            "digest": self._id([self._total_runs, nodes, edges]),
        }
        raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        try:
            with exclusive_file_lock(self.file.with_suffix(".lock"), timeout=1.0):
                fd, tmp_name = tempfile.mkstemp(
                    prefix=".exec-topo-", suffix=".tmp", dir=str(self.file.parent)
                )
                try:
                    with os.fdopen(fd, "wb") as handle:
                        handle.write(raw)
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(tmp_name, self.file)
                finally:
                    Path(tmp_name).unlink(missing_ok=True)
        except (OSError, TimeoutError, ValueError):
            self._disabled = True

    def _prune_ephemeral_locked(self, now: float) -> None:
        cutoff = now - EPHEMERAL_TTL_S
        for k, entry in list(self._ephemeral.items()):
            if entry.created <= cutoff:
                del self._ephemeral[k]
        while len(self._ephemeral) > MAX_EPHEMERAL_SCOPES:
            self._ephemeral.popitem(last=False)

    def _store_locked(self, scope_id: str, entry: _EphemeralEntry) -> None:
        self._ephemeral[scope_id] = entry
        self._ephemeral.move_to_end(scope_id)
        self._prune_ephemeral_locked(time.monotonic())

    def record_passive_failure(
        self, text: str, *, scope_id: str = ""
    ) -> tuple[ExecutionFrame, ...]:
        """Only the request that supplied the failure can use its frames."""
        if not scope_id or scope_id == "global":
            return ()
        frames = extract_execution_frames(self.root, text)
        if frames:
            with self._lock:
                self._store_locked(scope_id, _EphemeralEntry(time.monotonic(), frames))
        return frames

    def transfer_retry(self, previous: str, current: str) -> bool:
        """Move a single failed request to its explicit retry without renewing its TTL."""
        if not previous or not current or previous == current or "global" in (previous, current):
            return False
        with self._lock:
            self._prune_ephemeral_locked(time.monotonic())
            entry = self._ephemeral.get(previous)
            if not entry or not entry.frames or current in self._ephemeral:
                return False
            self._ephemeral[current] = self._ephemeral.pop(previous)
            return True

    def discard(self, scope_id: str) -> None:
        with self._lock:
            self._ephemeral.pop(scope_id, None)

    def _ensure_node_locked(self, rel_path: str, stamp: str, *, bump_df: bool) -> str:
        nid = self._node_key(rel_path)
        rec = self._nodes.get(nid)
        if rec is None:
            while len(self._nodes) >= MAX_DURABLE_NODES:
                evicted, _ = self._nodes.popitem(last=False)
                self._edges.pop(evicted, None)
                for bucket in self._edges.values():
                    bucket.pop(evicted, None)
            self._nodes[nid] = {"df": 1 if bump_df else 0, "stamp": stamp}
        else:
            if rec["stamp"] != stamp:
                # Structural file revision invalidates stale directional counts for this node
                self._edges.pop(nid, None)
                for bucket in self._edges.values():
                    bucket.pop(nid, None)
                rec["df"] = 1 if bump_df else max(1, rec["df"])
                rec["stamp"] = stamp
            elif bump_df:
                rec["df"] += 1
            self._nodes.move_to_end(nid)
        return nid

    def _bump_edge_locked(self, src_id: str, dst_id: str, *, directed: bool) -> None:
        if src_id == dst_id:
            return
        bucket = self._edges.setdefault(src_id, {})
        entry = bucket.get(dst_id)
        if entry is None:
            if len(bucket) >= MAX_EDGES_PER_NODE:
                weakest = min(
                    bucket,
                    key=lambda k: (bucket[k]["dir"], bucket[k]["co"]),
                )
                del bucket[weakest]
            entry = {"co": 0, "dir": 0}
            bucket[dst_id] = entry
        entry["co"] += 1
        if directed:
            entry["dir"] += 1

    def record_attested_trace(
        self,
        trace_data: Mapping[str, Any],
        *,
        passed: bool,
        scope_id: str = "global",
    ) -> dict[str, Any]:
        """Commit Tier-1 host-traced execution dependencies and exception spans."""
        raw_paths = trace_data.get("executed_paths") or ()
        raw_edges = trace_data.get("runtime_edges") or ()
        raw_focus = trace_data.get("focus_spans") or {}
        exc_frames = trace_data.get("exception_frames") or ()

        valid_stamps: dict[str, str] = {}
        for p in list(raw_paths)[:256]:
            if not isinstance(p, str):
                continue
            rel = _safe_repo_relpath(self.root, p)
            if rel is not None:
                stamp = self._content_stamp(rel)
                if stamp is not None:
                    valid_stamps[rel] = stamp

        directed_pairs: list[tuple[str, str]] = []
        for pair in list(raw_edges)[:512]:
            if isinstance(pair, (tuple, list)) and len(pair) == 2:
                u = _safe_repo_relpath(self.root, str(pair[0]))
                v = _safe_repo_relpath(self.root, str(pair[1]))
                if u and v and u != v:
                    for item in (u, v):
                        if item not in valid_stamps:
                            st = self._content_stamp(item)
                            if st is not None:
                                valid_stamps[item] = st
                    if u in valid_stamps and v in valid_stamps:
                        directed_pairs.append((u, v))

        with self._lock:
            now = time.monotonic()
            self._prune_ephemeral_locked(now)
            overlay = _EphemeralEntry(now)
            if isinstance(raw_focus, Mapping):
                for p, span in list(raw_focus.items())[:128]:
                    rel = _safe_repo_relpath(self.root, str(p))
                    if rel is not None and isinstance(span, (tuple, list)) and len(span) == 2:
                        syms = tuple(s for s in span[0] if isinstance(s, str) and s)[:16]
                        lns = tuple(x for x in span[1] if isinstance(x, int) and x > 0)[:32]
                        overlay.focus[rel] = (syms, lns)
            if not passed:
                overlay.frames = tuple(f for f in exc_frames if isinstance(f, ExecutionFrame))[:32]
            if scope_id and scope_id != "global":
                self._store_locked(scope_id, overlay)
            if not passed or self._disabled or not valid_stamps:
                return {"recorded_nodes": 0, "recorded_edges": 0}

            self._total_runs += 1
            node_ids = {
                rel: self._ensure_node_locked(rel, stamp, bump_df=True)
                for rel, stamp in sorted(valid_stamps.items())
            }
            edge_count = 0
            for u, v in directed_pairs:
                uid, vid = node_ids[u], node_ids[v]
                self._bump_edge_locked(uid, vid, directed=True)
                self._bump_edge_locked(vid, uid, directed=False)
                edge_count += 1

            # Bounded co-execution clique for small focused runs (<= 24 files)
            ordered_ids = list(node_ids.values())
            if len(ordered_ids) <= 24:
                directed_id_pairs = {(node_ids[u], node_ids[v]) for u, v in directed_pairs}
                for i, uid in enumerate(ordered_ids):
                    for vid in ordered_ids[i + 1 :]:
                        if (uid, vid) not in directed_id_pairs and (vid, uid) not in directed_id_pairs:
                            self._bump_edge_locked(uid, vid, directed=False)
                            self._bump_edge_locked(vid, uid, directed=False)
                            edge_count += 1

            self._save_locked()
            return {"recorded_nodes": len(node_ids), "recorded_edges": edge_count}

    def score_candidates(
        self,
        seed_paths: Sequence[str],
        candidate_paths: Sequence[str],
        *,
        scope_id: str = "global",
        include_passive_coverage: bool = False,
    ) -> dict[str, float]:
        """Score candidates via attested Ochiai/IDF runtime coupling + active failure loci."""
        clean_cands: list[str] = []
        for p in candidate_paths:
            rel = _safe_repo_relpath(self.root, p)
            if rel is not None:
                clean_cands.append(rel)
        scores = {p: 0.0 for p in clean_cands}
        if not clean_cands:
            return scores

        clean_seeds = [
            rel
            for p in seed_paths
            if (rel := _safe_repo_relpath(self.root, p)) is not None
        ]

        cov_map = read_coverage_lines(self.root) if include_passive_coverage else {}

        with self._lock:
            now = time.monotonic()
            self._prune_ephemeral_locked(now)
            entry = self._ephemeral.get(scope_id)
            frame_weights = {f.path: f.weight for f in entry.frames} if entry else {}

            live_seeds: list[tuple[str, int]] = []
            if not self._disabled and self._total_runs > 0:
                for sp in clean_seeds:
                    sid = self._node_key(sp)
                    smeta = self._nodes.get(sid)
                    if smeta is not None and smeta["stamp"] == self._content_stamp(sp):
                        live_seeds.append((sid, max(1, int(smeta["df"]))))

            n_runs = max(1, self._total_runs)
            for cand in clean_cands:
                val = 0.0
                # 1. Active failure-locus boost (Tier-2 or failed Tier-1)
                if cand in frame_weights:
                    val += 1.5 * frame_weights[cand]

                # 2. Durable SHA-bound Ochiai * IDF runtime specificity
                if live_seeds and not self._disabled:
                    cid = self._node_key(cand)
                    cmeta = self._nodes.get(cid)
                    if cmeta is not None and cmeta["stamp"] == self._content_stamp(cand):
                        cdf = max(1, int(cmeta["df"]))
                        idf = math.log((n_runs + 1.0) / (cdf + 0.5)) + 0.10
                        best_edge = 0.0
                        for sid, sdf in live_seeds:
                            if sid == cid:
                                continue
                            edge = self._edges.get(sid, {}).get(cid)
                            if edge is None or edge["co"] <= 0:
                                continue
                            ochiai = edge["co"] / math.sqrt(float(sdf) * float(cdf))
                            dir_mult = 1.35 if edge["dir"] > 0 else 1.0
                            best_edge = max(best_edge, ochiai * idf * dir_mult)
                        val += best_edge

                # 3. Optional passive .coverage presence when no stronger signal exists
                if include_passive_coverage and cand in cov_map:
                    lines = cov_map[cand]
                    if scope_id and scope_id != "global":
                        if entry is None:
                            entry = _EphemeralEntry(now)
                            self._store_locked(scope_id, entry)
                        if len(entry.focus) < 128:
                            entry.focus.setdefault(cand, ((), tuple(lines[:16])))
                    val += min(0.25, 0.05 + 0.01 * len(lines))

                scores[cand] = round(val, 6)
        return scores

    def rank_rescue_candidates(
        self,
        seed_paths: Sequence[str],
        excluded_paths: set[str],
        *,
        candidate_pool: Sequence[str] | None = None,
        scope_id: str = "global",
        limit: int = 3,
        min_score: float = 0.20,
    ) -> list[tuple[str, float]]:
        """Return omitted high-specificity runtime/failure files to inject before reranking."""
        if limit < 1:
            return []
        pool_set: set[str] = set()
        with self._lock:
            now = time.monotonic()
            self._prune_ephemeral_locked(now)
            entry = self._ephemeral.get(scope_id)
            if entry is not None:
                pool_set.update(f.path for f in entry.frames)
        if candidate_pool is not None:
            for p in candidate_pool:
                rel = _safe_repo_relpath(self.root, p)
                if rel is not None:
                    pool_set.add(rel)
        pool = sorted(pool_set - set(excluded_paths))
        if not pool:
            return []
        scored = self.score_candidates(
            seed_paths=seed_paths,
            candidate_paths=pool,
            scope_id=scope_id,
            include_passive_coverage=False,
        )
        passing = [(p, sc) for p, sc in scored.items() if sc >= min_score]
        passing.sort(key=lambda kv: (-kv[1], kv[0]))
        return passing[:limit]

    def focus_for_path(
        self, path: str, *, scope_id: str = "global"
    ) -> tuple[tuple[str, ...], tuple[int, ...]]:
        """Return ``(symbols, lines)`` execution/failure focus hints for ``path``."""
        rel = _safe_repo_relpath(self.root, path)
        if rel is None:
            return (), ()
        with self._lock:
            now = time.monotonic()
            self._prune_ephemeral_locked(now)
            entry = self._ephemeral.get(scope_id)
            if entry is None:
                return (), ()
            symbols, lines = entry.focus.get(rel, ((), ()))
            frames = [frame for frame in entry.frames if frame.path == rel]
            names = [frame.symbol for frame in frames if frame.symbol]
            locations = {frame.lineno for frame in frames if frame.lineno is not None}
            return tuple(dict.fromkeys([*names, *symbols]))[:16], tuple(sorted(locations.union(lines)))[:32]


__all__ = [
    "ExecutionFrame",
    "ExecutionTopology",
    "SCHEMA",
    "extract_execution_frames",
    "parse_tracer_execution",
    "read_coverage_lines",
]
