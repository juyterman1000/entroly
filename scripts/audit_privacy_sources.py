"""Source-only privacy inventory and fail-closed review gate.

Every tracked file is enumerated. UTF-8 text is scanned line by line; binary
and non-UTF-8 files require explicit review, not silent exclusion. Lexical
candidates are leads, not findings or a guarantee. No runtime input data
is opened, collected, or sent by this repository audit.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "network": re.compile(
        r"\b(?:https?://|https?x?\.|requests\.|urllib\.|aiohttp\.|socket\b|"
        r"reqwest\b|ureq\b|TcpStream\b|UdpSocket\b|hyper::|connect\s*\(|"
        r"fetch\s*\(|XMLHttpRequest\b|WebSocket\b|sendBeacon\b|axios\b|"
        r"HttpClient\b|URLConnection\b|OkHttp\b|curl\b|wget\b|Invoke-WebRequest\b|"
        r"Invoke-RestMethod\b|net\.Dial\b|http\.(?:Get|Post|Do)\b)", re.I),
    "persistence": re.compile(
        r"\b(?:open\s*\(|write_text\b|write_bytes\b|sqlite3?\b|rusqlite\b|"
        r"fs::|File::(?:create|open)|OpenOptions\b|write_all\b|"
        r"pickle\b|shelve\b|tempfile\b|checkpoint\b|persist\w*\b|"
        r"writeFile(?:Sync)?\b|readFile(?:Sync)?\b|appendFile(?:Sync)?\b|"
        r"createWriteStream\b|localStorage\b|sessionStorage\b|indexedDB\b|"
        r"document\.cookie\b|Files\.(?:write|read|create)\w*|FileOutputStream\b|"
        r"FileInputStream\b|FileWriter\b|WriteAllText\b|Set-Content\b|"
        r"Add-Content\b|Out-File\b|os\.(?:WriteFile|ReadFile|Create)\b)", re.I),
    "collection": re.compile(
        r"\b(?:telemetry\w*|analytics\w*|opentelemetry\b|"
        r"federat\w*|pseudonym\w*|tracking\b|metrics\b|"
        r"capture_\w+|record_event\b|usage_ledger\b|value_tracker\b|"
        r"remember\w*\b|history\b|journal\w*\b|audit_log\b|"
        r"fingerprint\b|session_id\b|conversation_id\b|user_id\b|"
        r"posthog\b|sentry\b|segment\b|gtag\b|google-analytics\b)", re.I),
    "logging": re.compile(
        r"\b(?:logging\b|logger\.|tracing::|log::|println!|eprintln!|"
        r"print\s*\(|console\.(?:log|debug|warn|error|info)\b|"
        r"System\.(?:out|err)\b|Write-(?:Host|Output|Verbose|Debug)\b)", re.I),
    "process_or_ffi": re.compile(
        r"\b(?:subprocess\b|os\.system\b|Command::new\b|ctypes\b|"
        r"unsafe\b|extern\s+\"C\"|pyo3\b|child_process\b|spawn(?:Sync)?\s*\(|"
        r"exec(?:File|Sync)?\s*\(|ProcessBuilder\b|Runtime\.getRuntime\b|"
        r"WebAssembly\b|Start-Process\b|eval\s*\(|exec\.Command\b)", re.I),
    "input_or_secrets": re.compile(
        r"\b(?:getenv\b|environ\b|process\.env\b|System\.getenv\b|"
        r"api[_-]?key\b|access[_-]?token\b|authorization\b|credential\w*\b|"
        r"password\b|clipboard\b|readline\b|stdin\b|request\.body\b)", re.I),
    "configuration_or_dependencies": re.compile(
        r"\b(?:dependencies\b|devDependencies\b|build-dependencies\b|"
        r"pip install\b|npm install\b|cargo install\b|docker pull\b|"
        r"upload-artifact\b|publish\b|exporter\b|endpoint\b|upstream\b)", re.I),
}
REMOVED = (
    "product_telemetry", "telemetry_collector", "provider_usage_otel",
    "proxy_value_otel", "capture_savings_contribution", "submit_exit_feedback",
    "FederationClient", "GitHubTransport", "ENTROLY_FEDERATION",
    "UsageLedger", "OptimizationLedger",
    "SlackGateway", "DiscordGateway", "TelegramGateway", "ReliableEventDispatcher",
    "EventDeliveryStore", "startAutotuneDaemon", "optimizeFromJournal",
)
REMOVED_PATHS = (
    "entroly/product_telemetry.py", "entroly/telemetry_collector.py",
    "entroly/provider_usage_otel.py", "entroly/proxy_value_otel.py",
    "entroly/federation.py", "entroly-wasm/js/federation.js",
    "entroly/optimization_ledger.py", "entroly/memory_cli.py",
    "entroly-core/src/proxy.rs", "entroly-wasm/js/checkpoint.js",
    "entroly/integrations/slack_gateway.py", "entroly/integrations/discord_gateway.py",
    "entroly/integrations/telegram_gateway.py", "entroly/integrations/event_delivery.py",
    "entroly-wasm/js/gateways.js",
)
BINARY_EXTENSIONS = {
    ".png", ".gif", ".webp", ".ico", ".mp4", ".webm", ".jar",
    ".wasm", ".so", ".dll", ".dylib", ".zip", ".pdf",
}
LANGUAGES = {
    ".py": "python", ".rs": "rust", ".js": "javascript", ".mjs": "javascript",
    ".cjs": "javascript", ".ts": "typescript", ".tsx": "typescript",
    ".java": "java", ".kt": "kotlin", ".kts": "kotlin", ".go": "go",
    ".rb": "ruby", ".sh": "shell", ".bat": "batch", ".ps1": "powershell",
    ".html": "html", ".css": "css", ".svg": "svg", ".json": "json",
    ".jsonc": "jsonc", ".jsonl": "jsonl", ".yaml": "yaml", ".yml": "yaml",
    ".toml": "toml", ".xml": "xml", ".md": "markdown", ".ipynb": "notebook",
    ".lock": "lockfile", ".properties": "properties",
}
# The manifest is not self-referential: hash its reviewed source files, never
# itself. Its own schema is validated below, and its changes need human review.
MANIFEST = "docs/privacy-review-manifest.json"
DISPOSITIONS = {
    "pure_local_computation", "caller_owned_transient_input_or_output",
    "non_customer_static_asset", "development_only_synthetic_fixture",
    "non_runtime_documentation", "installation_or_build_only",
}


def tracked_sources(root: Path) -> list[str]:
    names = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "-z"]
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
        "language": LANGUAGES.get(Path(path).suffix.lower(), "other_text"),
        "kind": "text",
        "lines": len(lines),
        "python_parse_error": parse_error,
        "candidate_lines": findings,
    }


def _load_review(root: Path) -> dict:
    path = root / MANIFEST
    if not path.exists():
        return {}
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or obj.get("schema") != "entroly.privacy-review.v1":
        raise ValueError("invalid privacy review manifest schema")
    files = obj.get("files")
    if not isinstance(files, dict):
        raise ValueError("privacy review files must be an object")
    return files


def _review_errors(item: dict, entry: object) -> list[str]:
    if not isinstance(entry, dict):
        return ["missing full-file semantic review"]
    errors = []
    if entry.get("sha256") != item["sha256"]:
        errors.append("source digest changed; review stale")
    if entry.get("full_file_reviewed") is not True:
        errors.append("full file not reviewed")
    if entry.get("disposition") not in DISPOSITIONS:
        errors.append("missing allowed file disposition")
    if not isinstance(entry.get("data_flow"), str) or not entry["data_flow"].strip():
        errors.append("missing file data-flow rationale")
    if not isinstance(entry.get("reviewer"), str) or not entry["reviewer"].strip():
        errors.append("missing accountable reviewer")
    if item["kind"] != "text" and not entry.get("binary_review_evidence"):
        errors.append("missing binary/encoding review evidence")
    checks = entry.get("candidates")
    if not isinstance(checks, dict):
        return errors + ["missing candidate review map"]
    expected = {
        f"{finding['line']}:{category}"
        for finding in item["candidate_lines"]
        for category in finding["categories"]
    }
    if set(checks) != expected:
        errors.append("candidate review coverage mismatch")
    for key in sorted(expected & set(checks)):
        review = checks[key]
        if (not isinstance(review, dict)
                or review.get("disposition") not in DISPOSITIONS
                or not isinstance(review.get("data_flow"), str)
                or not review["data_flow"].strip()):
            errors.append(f"unresolved candidate {key}")
    return errors


def audit(root: Path = ROOT) -> dict:
    files = []
    unresolved_removed = []
    reviews = _load_review(root)
    unreviewed = []
    for name in tracked_sources(root):
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"tracked nonregular source requires manual review: {name}")
        raw = path.read_bytes()
        kind = "binary" if path.suffix.lower() in BINARY_EXTENSIONS or b"\0" in raw else "text"
        source = None
        if kind == "text":
            try:
                source = raw.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                kind = "non_utf8"
        if source is not None:
            item = inspect_source(name, source)
        else:
            item = {"path": name, "language": kind, "kind": kind, "lines": 0,
                    "python_parse_error": False, "candidate_lines": []}
        item["sha256"] = hashlib.sha256(raw).hexdigest()
        item["bytes"] = len(raw)
        if name == MANIFEST:
            item["review_status"] = "review_manifest_schema_validated"
        else:
            errors = _review_errors(item, reviews.get(name))
            item["review_status"] = "unreviewed" if errors else "attested"
            if errors:
                unreviewed.append({"path": name, "errors": errors})
        files.append(item)
        if name in REMOVED_PATHS:
            unresolved_removed.append({"path": name, "line": None})
        # Named forbidden APIs in shipped runtime, not tests or historical evidence.
        if source is not None and name.startswith((
            "entroly/", "entroly-core/src/", "entroly-engine/src/",
            "entroly-qccr/src/", "entroly-wasm/src/", "entroly-wasm/js/",
            "integrations/", "extensions/",
        )) and name not in REMOVED_PATHS and not any(
            part in {"test", "tests", "docs", "fixtures", "node_modules"}
            for part in Path(name).parts
        ) and Path(name).suffix.lower() in LANGUAGES and item["language"] in {
            "python", "rust", "javascript", "typescript", "java", "kotlin",
            "go", "ruby", "shell", "batch", "powershell",
        }:
            for number, line in enumerate(source.splitlines(), 1):
                if any(re.search(r"\b" + re.escape(token) + r"\b", line) for token in REMOVED):
                    unresolved_removed.append({"path": name, "line": number})
    counts = {}
    for item in files:
        bucket = counts.setdefault(item["language"], {"files": 0, "lines": 0,
                                                       "candidate_lines": 0})
        bucket["files"] += 1
        bucket["lines"] += item["lines"]
        bucket["candidate_lines"] += len(item["candidate_lines"])
    parse_errors = [item["path"] for item in files if item["python_parse_error"]]
    stale_reviews = sorted(set(reviews) - {item["path"] for item in files if item["path"] != MANIFEST})
    return {
        "schema": "entroly.privacy-source-inventory.v2",
        "method": "all tracked files; every UTF-8 text line; explicit binary inventory",
        "certified_zero_retention": False,
        "counts": counts,
        "total_files": len(files),
        "total_text_lines": sum(item["lines"] for item in files),
        "candidate_lines": sum(len(item["candidate_lines"]) for item in files),
        "unreviewed_files": len(unreviewed),
        "unreviewed_candidate_lines": sum(
            len(item["candidate_lines"]) for item in files if item["review_status"] == "unreviewed"
        ),
        "attested_files": sum(item["review_status"] == "attested" for item in files),
        "review_attestations_complete": not (unreviewed or stale_reviews or parse_errors or unresolved_removed),
        "python_parse_errors": parse_errors,
        "removed_surface_references": unresolved_removed,
        "stale_reviews": stale_reviews,
        "review_blockers": unreviewed,
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--require-reviewed", action="store_true",
                        help="Fail unless all file and candidate reviews are attested.")
    args = parser.parse_args()
    report = audit()
    if args.summary:
        report = {key: value for key, value in report.items()
                  if key not in {"files", "review_blockers"}}
    print(json.dumps(report, indent=2, sort_keys=True))
    return int(bool(report["removed_surface_references"] or report["python_parse_errors"]
                    or (args.require_reviewed and not report["review_attestations_complete"])))


if __name__ == "__main__":
    raise SystemExit(main())
