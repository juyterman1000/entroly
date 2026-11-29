#!/usr/bin/env python3
"""Hold the published network-recipient table to what the runtime can contact.

``PRIVACY.md`` names every network recipient and the switch that activates it.
That table was hand-maintained with nothing comparing it against the code, so it
drifted: the container image pull reached ``ghcr.io`` from the default console
entry point while the table listed seven other recipients and not that one. A
reader auditing the local-first claim had no way to see the difference.

This is the same failure as a hand-maintained list of version surfaces. The list
is what fails, so the list stops being the source of truth: the runtime is, and
the table is checked against it.

Two directions are enforced, because either alone can pass while disclosure is
wrong:

* **code -> table.** Every external host written in live ``entroly/`` code must
  be classified here, and every contacted one must name a row that exists in
  ``PRIVACY.md``. A new destination fails until it is disclosed.
* **table -> code.** Every row this file claims to exist in ``PRIVACY.md`` must
  actually be there, so renaming or deleting a row cannot silently orphan a
  destination that is still reachable.

Host strings inside docstrings and comments are not destinations. Comments never
reach the AST, and docstrings are skipped explicitly, which is what separates a
paper citation from a request: before that filter the tree showed 105 hosts, of
which roughly none were contacted.

Classifying a host as ``MENTIONED`` asserts that no code path passes it to a
network client. It is a claim a reviewer can check, and it is deliberately a
denylist: a host added to neither mapping fails rather than defaulting to safe.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "entroly"
POLICY = ROOT / "PRIVACY.md"

# Hosts the runtime can contact, mapped to the PRIVACY.md row that discloses them.
CONTACTED: dict[str, str] = {
    "api.anthropic.com": "Cloud LLM proxy",
    "api.openai.com": "Cloud LLM proxy",
    "generativelanguage.googleapis.com": "Cloud LLM proxy",
    "openrouter.ai": "Cloud LLM proxy",
    "api.githubcopilot.com": "Cloud LLM proxy",
    "githubcopilot.com": "Cloud LLM proxy",
    "ghe.com": "Cloud LLM proxy",
    "api.github.com": "Federation",
    "api.telegram.org": "Notifications",
    "pypi.org": "Update check",
    "ghcr.io": "Container image",
}

# Hosts written in live code that no path hands to a network client.
# The reason is the claim under review; keep it specific enough to re-check.
MENTIONED: dict[str, str] = {
    "chatgpt.com": (
        "advisory text in `entroly doctor` explaining that a ChatGPT-auth Codex "
        "bypasses OPENAI_BASE_URL, so the proxy observes nothing"
    ),
    "github.com": (
        "generated agent-skill template content and documentation links written "
        "into files on disk, never requested"
    ),
    "juyterman1000.github.io": (
        "default `public_origin` of the self-hosted collector application, which "
        "is the receiving side and does not originate requests"
    ),
}

HOST_RE = re.compile(
    r"(?:https?://|\b)([a-z0-9][a-z0-9.\-]*\.(?:com|org|net|io|dev|ai|sh|co|app|gov|me))\b",
    re.IGNORECASE,
)

# Loopback and reserved documentation names are not external recipients.
EXEMPT_EXACT = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}
EXEMPT_SUFFIX = (".local", ".example.com", ".invalid", ".test")


def _docstring_constants(tree: ast.AST) -> set[int]:
    """Identify every Constant node used as a docstring, by object identity."""
    found: set[int] = set()
    holders = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    for node in ast.walk(tree):
        if not isinstance(node, holders):
            continue
        body = getattr(node, "body", [])
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            found.add(id(body[0].value))
    return found


def _is_exempt(host: str) -> bool:
    return host in EXEMPT_EXACT or host.endswith(EXEMPT_SUFFIX)


def scan_package(package: Path) -> dict[str, list[str]]:
    """Map each external host in live code to the sites that write it."""
    sites: dict[str, list[str]] = {}
    for path in sorted(package.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            # An unparseable module cannot be audited; the test suite owns syntax.
            continue
        skip = _docstring_constants(tree)
        try:
            # Repo-relative keeps the reported site clickable; an out-of-tree
            # package (the tests scan a temporary one) has no such prefix.
            rel = path.relative_to(ROOT).as_posix()
        except ValueError:
            rel = path.as_posix()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                continue
            if id(node) in skip:
                continue
            for match in HOST_RE.finditer(node.value):
                host = match.group(1).lower().rstrip(".")
                if _is_exempt(host):
                    continue
                sites.setdefault(host, []).append(f"{rel}:{node.lineno}")
    return sites


def disclosed_rows(policy_text: str) -> set[str]:
    """Row labels present in the network-recipient table."""
    rows: set[str] = set()
    for line in policy_text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) >= 2 and cells[0] and not set(cells[0]) <= set("-: "):
            rows.add(cells[0])
    return rows


def check() -> list[str]:
    failures: list[str] = []
    sites = scan_package(PACKAGE)
    policy_text = POLICY.read_text(encoding="utf-8")
    rows = disclosed_rows(policy_text)

    # code -> table
    for host in sorted(sites):
        if host in CONTACTED:
            row = CONTACTED[host]
            if row not in rows:
                failures.append(
                    f"{host} is contacted and mapped to PRIVACY.md row {row!r}, "
                    f"but no such row exists. First site: {sites[host][0]}"
                )
            continue
        if host in MENTIONED:
            continue
        failures.append(
            f"{host} appears in live code but is classified in neither CONTACTED "
            f"nor MENTIONED. If the runtime can reach it, add it to CONTACTED and "
            f"disclose it in PRIVACY.md; if it is only written or printed, add it "
            f"to MENTIONED with the reason. Sites: {', '.join(sites[host][:3])}"
        )

    # table -> code
    for host, row in sorted(CONTACTED.items()):
        if row not in rows:
            failures.append(
                f"CONTACTED maps {host} to PRIVACY.md row {row!r}, which is absent "
                f"from the table."
            )
    for host in sorted(set(CONTACTED) | set(MENTIONED)):
        if host not in sites:
            failures.append(
                f"{host} is classified here but no longer appears in live code. "
                f"Remove the stale entry so the mapping keeps describing the runtime."
            )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list", action="store_true", help="print the classified hosts and exit"
    )
    args = parser.parse_args()

    if args.list:
        sites = scan_package(PACKAGE)
        print(f"{len(sites)} external hosts in live entroly/ code\n")
        for host in sorted(sites):
            kind = "CONTACTED" if host in CONTACTED else (
                "mentioned" if host in MENTIONED else "UNCLASSIFIED"
            )
            detail = CONTACTED.get(host) or MENTIONED.get(host, "")
            print(f"  [{kind:<12}] {host:<36} {len(sites[host]):>2} site(s)  {detail[:60]}")
        return 0

    failures = check()
    if failures:
        print("Network-recipient disclosure is out of date:\n", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        print(
            f"\n{len(failures)} problem(s). PRIVACY.md is the published answer to "
            "'what does this contact'; it has to match the runtime.",
            file=sys.stderr,
        )
        return 1
    print("Network-recipient disclosure matches the runtime.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
