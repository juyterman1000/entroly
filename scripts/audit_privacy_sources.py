"""Inventory potential data boundaries in every tracked Python/Rust source line.

Static triage, not a semantic or runtime privacy certification. The report
contains only repository-relative source locations, categories and counts; it
never reads customer workspaces, environment values, logs or runtime stores.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "network": re.compile(
        r"\b(?:https?://|https?x?\.|requests\.|urllib\.|aiohttp\.|socket\b|"
        r"reqwest\b|ureq\b|TcpStream\b|UdpSocket\b|hyper::|connect\s*\()",
        re.I,
    ),
    "persistence": re.compile(
        r"\b(?:open\s*\(|write_text\b|write_bytes\b|sqlite3?\b|rusqlite\b|"
        r"fs::|File::(?:create|open)|OpenOptions\b|write_all\b|"
        r"pickle\b|shelve\b|tempfile\b|checkpoint\b|persist\w*\b)",
        re.I,
    ),
    "collection": re.compile(
        r"\b(?:telemetry\w*|analytics\w*|opentelemetry\b|"
        r"federat\w*|pseudonym\w*|tracking\b|metrics\b|"
        r"capture_\w+|record_event\b|usage_ledger\b|value_tracker\b)",
        re.I,
    ),
    "logging": re.compile(
        r"\b(?:logging\b|logger\.|tracing::|log::|"
        r"println!|eprintln!|print\s*\()",
        re.I,
    ),
    "process_or_ffi": re.compile(
        r"\b(?:subprocess\b|os\.system\b|Command::new\b|"
        r"ctypes\b|unsafe\b|extern\s+\"C\"|pyo3\b)",
        re.I,
    ),
}
REMOVED = (
    "product_telemetry", "telemetry_collector", "provider_usage_otel",
    "proxy_value_otel", "capture_savings_contribution", "submit_exit_feedback",
    "FederationClient", "GitHubTransport", "ENTROLY_FEDERATION",
)


def tracked_sources(root: Path) -> list[str]:
    names = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "-z", "--", "*.py", "*.rs"]
    ).decode("utf-8", errors="strict").split("\0")
    return sorted(set(name for name in names if name))


def inspect_source(path: str, source: str) -> dict:
    findings = []
    lines = source.splitlines()
    for number, line in enumerate(lines, 1):
        categories = sorted(name for name, pattern in PATTERNS.items() if pattern.search(line))
        if categories:
            findings.append({"line": number, "categories": categories})
    parse_error = False
    if path.endswith(".py"):
        try:
            ast.parse(source, filename=path)
        except SyntaxError:
            parse_error = True
    return {
        "path": path,
        "language": "python" if path.endswith(".py") else "rust",
        "lines": len(lines),
        "python_parse_error": parse_error,
        "candidate_lines": findings,
    }


def audit(root: Path = ROOT) -> dict:
    files = []
    unresolved_removed = []
    for name in tracked_sources(root):
        path = root / name
        if path.is_symlink():
            raise ValueError(f"tracked source symlink requires manual review: {name}")
        source = path.read_text(encoding="utf-8", errors="strict")
        files.append(inspect_source(name, source))
        # Only shipped runtime roots, not tests/benchmarks/historical evidence.
        if name.startswith(("entroly/", "entroly-core/src/", "entroly-engine/src/",
                            "entroly-qccr/src/", "entroly-wasm/src/")):
            for number, line in enumerate(source.splitlines(), 1):
                if any(re.search(r"\b" + re.escape(item) + r"\b", line) for item in REMOVED):
                    unresolved_removed.append({"path": name, "line": number})
    counts = {
        lang: {
            "files": sum(item["language"] == lang for item in files),
            "lines": sum(item["lines"] for item in files if item["language"] == lang),
            "candidate_lines": sum(len(item["candidate_lines"]) for item in files
                                   if item["language"] == lang),
        }
        for lang in ("python", "rust")
    }
    return {
        "schema": "entroly.privacy-source-inventory.v1",
        "method": "all tracked Python/Rust lines; lexical candidates, Python parse status",
        "certified_zero_retention": False,
        "counts": counts,
        "removed_surface_references": unresolved_removed,
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    report = audit()
    if args.summary:
        report = {key: value for key, value in report.items() if key != "files"}
    print(json.dumps(report, indent=2, sort_keys=True))
    return int(bool(report["removed_surface_references"]))


if __name__ == "__main__":
    raise SystemExit(main())
