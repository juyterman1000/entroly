"""Docs-code sync gate: keep the published docs honest against the code.

Published docs rot when their code samples reference APIs that were later
renamed or removed — a documented ``from x import OldName`` that now raises on
import, wrong config fields, dead import paths. Entroly's differentiator is
verifiable honesty; this gate makes "every documented API actually exists" a CI
invariant so the docs cannot silently drift from the code.

Two checks, both high-signal and low-false-positive:

1. Every ``from entroly[...] import Name`` in the docs resolves to a real,
   importable symbol.
2. Every ``entroly <subcommand>`` shown in a code context is a real CLI
   subcommand (or a known command routed before argparse).
"""

from __future__ import annotations

import importlib
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

DOC_FILES = [
    ROOT / "README.md",
    ROOT / "PYPI_README.md",
    *sorted((ROOT / "docs").glob("*.md")),
]

# Commands entroly routes to a local handler *before* argparse (so they do not
# appear in ``entroly --help``), but are real, shipped, and documented.
ROUTED_COMMANDS = frozenset({"memory", "routing"})

# `uvx --from entroly entroly` names the package then the console script; the
# token after `entroly ` there is the command name itself, not a subcommand.
NON_SUBCOMMAND_TOKENS = frozenset({"entroly"})

_IMPORT_RE = re.compile(
    r"^\s*from (entroly(?:\.[\w.]+)?) import ([A-Za-z0-9_,\s]+?)\s*(?:#.*)?$"
)
# `entroly <cmd>` only inside inline code (`...`) or a ``` fenced block ``` —
# never from prose, which would false-match ("the entroly server ...").
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_CMD_RE = re.compile(r"\bentroly ([a-z][a-z-]{2,})\b")
_ENV_VAR_RE = re.compile(r"\bENTROLY_[A-Z0-9_]+\b")
_MARKDOWN_LINK_TARGET_RE = re.compile(r"\]\([^\n)]*\)")
# Generated inventories and architecture docs legitimately name files such as
# `ENTROLY_VERIFIED_MAP.md`. Those are file literals, not configuration knobs.
# Mask only compact backticked path/file tokens that contain a conventional
# extension; assignments such as `ENTROLY_DIR=/tmp/x` therefore remain visible.
_MARKDOWN_FILE_LITERAL_RE = re.compile(
    r"`(?=[^`\n=]*\.[A-Za-z0-9][A-Za-z0-9._-]*`)[^`\n=]+`"
)


def _doc_texts() -> list[tuple[str, str]]:
    return [
        (p.name, p.read_text(encoding="utf-8", errors="replace"))
        for p in DOC_FILES
        if p.exists()
    ]


def _documented_imports() -> list[tuple[str, str, str]]:
    """(doc_name, module, symbol) for every single-line entroly import."""
    out: list[tuple[str, str, str]] = []
    for name, text in _doc_texts():
        for line in text.splitlines():
            match = _IMPORT_RE.match(line)
            if not match:
                continue
            module, names = match.group(1), match.group(2)
            if "(" in names or "\\" in names:
                continue  # parenthesized/continued multiline import — skip
            for symbol in (value.strip() for value in names.split(",")):
                if symbol.isidentifier():
                    out.append((name, module, symbol))
    return out


def _code_spans(text: str) -> list[str]:
    """Inline-code spans plus fenced code blocks — the command-bearing contexts."""
    spans = _INLINE_CODE_RE.findall(text)
    in_fence = False
    buffer: list[str] = []
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            if in_fence:
                spans.append("\n".join(buffer))
                buffer = []
            in_fence = not in_fence
            continue
        if in_fence:
            buffer.append(line)
    return spans


def _documented_env_vars(text: str) -> set[str]:
    """Return advertised env vars, excluding Markdown destinations/file names."""
    visible_text = _MARKDOWN_LINK_TARGET_RE.sub("]()", text)
    visible_text = _MARKDOWN_FILE_LITERAL_RE.sub("``", visible_text)
    return set(_ENV_VAR_RE.findall(visible_text))


def _real_cli_subcommands() -> set[str]:
    help_text = subprocess.run(
        [sys.executable, "-m", "entroly", "--help"],
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout
    match = re.search(r"\{([a-z0-9,\-]+)\}", help_text)
    return set(match.group(1).split(",")) if match else set()


def test_documented_entroly_imports_resolve() -> None:
    """Every `from entroly import X` in the docs must import cleanly."""
    broken: list[str] = []
    seen: set[tuple[str, str]] = set()
    for doc, module, symbol in _documented_imports():
        if (module, symbol) in seen:
            continue
        seen.add((module, symbol))
        try:
            imported = importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001 — report, don't crash the gate
            broken.append(
                f"{doc}: `from {module} import {symbol}` -> "
                f"{type(exc).__name__}: {exc}"
            )
            continue
        if not hasattr(imported, symbol):
            broken.append(
                f"{doc}: `from {module} import {symbol}` -> "
                f"{symbol} is not exported by {module}"
            )
    assert not broken, (
        "Documented entroly imports no longer resolve "
        "(docs drifted from code):\n" + "\n".join(broken)
    )
    assert seen, "expected to find documented entroly imports to check"


def test_documented_env_vars_are_wired() -> None:
    """Every ENTROLY_* env var named in the docs must be read somewhere in code.

    Guards against advertising configuration knobs that nothing consumes.
    """
    documented: dict[str, str] = {}
    for name, text in _doc_texts():
        for variable in _documented_env_vars(text):
            documented.setdefault(variable, name)
    assert documented, "expected documented ENTROLY_* variables"

    wired: set[str] = set()
    for py_file in (ROOT / "entroly").rglob("*.py"):
        wired.update(
            _ENV_VAR_RE.findall(py_file.read_text(encoding="utf-8", errors="replace"))
        )
    for rust_file in (ROOT / "entroly-core" / "src").rglob("*.rs"):
        wired.update(
            _ENV_VAR_RE.findall(rust_file.read_text(encoding="utf-8", errors="replace"))
        )

    unwired = {value: source for value, source in documented.items() if value not in wired}
    assert not unwired, (
        "Docs advertise ENTROLY_* env vars that no code reads:\n"
        + "\n".join(
            f"  {variable}  (in {source})"
            for variable, source in sorted(unwired.items())
        )
    )


def test_env_var_scanner_ignores_markdown_link_destinations() -> None:
    text = (
        "Use `ENTROLY_PORT` with the "
        "[verified map](architecture/ENTROLY_VERIFIED_MAP.md)."
    )
    assert _documented_env_vars(text) == {"ENTROLY_PORT"}


def test_env_var_scanner_ignores_backticked_file_literals() -> None:
    text = (
        "Use `ENTROLY_PORT`; inventory files include "
        "`docs/architecture/ENTROLY_VERIFIED_MAP.md` and "
        "`ENTROLY_WIN_MASTER_PROMPT.md`. Keep "
        "`ENTROLY_DIR=/tmp/entroly` configurable."
    )
    assert _documented_env_vars(text) == {"ENTROLY_PORT", "ENTROLY_DIR"}


def test_documented_cli_subcommands_exist() -> None:
    """Every `entroly <subcommand>` shown in a code context must be real."""
    real_subcommands = _real_cli_subcommands()
    valid = real_subcommands | ROUTED_COMMANDS | NON_SUBCOMMAND_TOKENS
    assert len(real_subcommands) > 20, (
        "CLI help parse failed — cannot validate subcommands"
    )

    unknown: dict[str, str] = {}
    for name, text in _doc_texts():
        for span in _code_spans(text):
            for command in _CMD_RE.findall(span):
                if command not in valid:
                    unknown.setdefault(command, name)
    assert not unknown, (
        "Docs reference entroly subcommands that do not exist "
        "(add to ROUTED_COMMANDS if routed before argparse):\n"
        + "\n".join(
            f"  entroly {command}  (in {source})"
            for command, source in sorted(unknown.items())
        )
    )


@pytest.mark.timeout(360)
def test_current_tree_respects_external_name_policy() -> None:
    """The permanent repository-wide policy must pass without exclusions.

    The marker is load-bearing, not decorative. This test allows its subprocess
    300s (see the comment below for why), but the documented suite command is
    ``pytest tests/ --timeout=60``, so pytest cancelled the test at 60s and
    raised its own timeout traceback before the subprocess budget could ever
    apply. The scan measures ~90s on this checkout, so the deliberately widened
    300s allowance was unreachable and the gate reported an opaque pytest
    timeout on every run -- precisely the "cannot distinguish policy broken from
    machine slow" failure the allowance was raised to prevent. A per-test marker
    outranks the global flag, so the budget this test reasons about is the one
    actually enforced.
    """
    try:
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_external_name_policy.py")],
            cwd=ROOT,
            capture_output=True,
            text=True,
            # The scan digests every sliding window of every line in the tree.
            # At 60s this raised TimeoutExpired on a loaded machine, so the
            # failure said "timed out" and never named the offending file --
            # a gate that cannot tell "policy broken" from "machine slow".
            # The scan now runs in ~42s locally; this leaves real slack.
            timeout=300,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:  # pragma: no cover - CI pathology
        raise AssertionError(
            "external-name policy scan did not finish in 300s. This is a "
            "performance failure of the scan, not evidence of a violation; "
            "do not 'fix' it by deleting files."
        ) from exc

    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert "external-name policy check passed" in completed.stdout


HTML_DOC_FILES = sorted((ROOT / "docs").glob("*.html"))
_PRE_RE = re.compile(r"<pre[^>]*>(.*?)</pre>", re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")


def _html_pre_lines(path: Path) -> list[str]:
    import html

    text = path.read_text(encoding="utf-8", errors="replace")
    lines: list[str] = []
    for block in _PRE_RE.findall(text):
        lines.extend(html.unescape(_TAG_RE.sub("", block)).splitlines())
    return lines


def _registered_mcp_tools() -> set[str]:
    from entroly.server import create_mcp_server

    server, _engine = create_mcp_server()
    return set(server._tool_manager._tools)


def test_html_doc_entroly_imports_resolve() -> None:
    """Python samples in the HTML guides must import real names."""
    broken: list[str] = []
    checked = 0
    for path in HTML_DOC_FILES:
        for line in _html_pre_lines(path):
            match = _IMPORT_RE.match(line)
            if not match:
                continue
            module = importlib.import_module(match.group(1))
            for symbol in (value.strip() for value in match.group(2).split(",")):
                checked += 1
                if not hasattr(module, symbol):
                    broken.append(f"{path.name}: from {match.group(1)} import {symbol}")
    assert checked, "expected documented entroly imports in the HTML guides"
    assert not broken, "\n".join(broken)


def test_html_doc_role_commands_parse() -> None:
    import shlex

    import entroly.cli as cli
    from entroly.cli_parser import build_cli_parser

    parser = build_cli_parser(
        version="test",
        wrap_agent_names=cli._wrap_agent_names,
        reason_options=cli._EXIT_REASON_OPTIONS,
        benefit_options=cli._EXIT_BENEFIT_OPTIONS,
        surface_options=cli._EXIT_SURFACE_OPTIONS,
        duration_options=cli._EXIT_DURATION_OPTIONS,
    )
    commands = [
        (path.name, line.strip())
        for path in HTML_DOC_FILES
        for line in _html_pre_lines(path)
        if re.match(r"\s*entroly role\b", line)
    ]
    assert commands
    for doc, command in commands:
        argv = shlex.split(command, comments=True)[1:]
        try:
            args = parser.parse_args(argv)
        except SystemExit as exc:  # argparse error
            raise AssertionError(f"{doc}: `{command}` does not parse") from exc
        assert args.role_action == "apply" or args.preset, f"{doc}: {command}"


def test_html_doc_mcp_tool_names_are_registered() -> None:
    """Tool names shown as MCP tools in the HTML guides must exist."""
    documented: dict[str, str] = {}
    guide = ROOT / "docs" / "mcp-server-guide.html"
    tool_table = (
        guide.read_text(encoding="utf-8")
        .split("<h2>MCP Tools Provided by Entroly</h2>", 1)[1]
        .split("</table>", 1)[0]
    )
    for name in re.findall(r"<tr><td><code>(\w+)</code></td>", tool_table):
        documented[name] = guide.name
    for path in HTML_DOC_FILES:
        text = path.read_text(encoding="utf-8", errors="replace")
        for name in re.findall(r"<code>(\w+)</code> MCP tool", text):
            documented[name] = path.name
    assert documented
    registered = _registered_mcp_tools()
    unknown = {name: doc for name, doc in documented.items() if name not in registered}
    assert not unknown, unknown


BENCHMARK_COMMAND_DOCS = [
    ROOT / "docs" / "benchmarks" / "compression-latency.md",
    ROOT / "docs" / "benchmarks" / "compression-frontier.md",
    ROOT / "docs" / "benchmarks" / "compression-gauntlet.md",
    ROOT / "docs" / "benchmarks" / "competitive-evidence-matrix.md",
    ROOT / "benchmarks" / "results" / "compression_gauntlet.md",
]
_BENCH_RUN_RE = re.compile(r"^python -m (benchmarks\.\w+) run\b")


class _ParsedOK(Exception):
    pass


def _documented_benchmark_runs() -> list[tuple[str, str, list[str]]]:
    import shlex

    runs: list[tuple[str, str, list[str]]] = []
    for path in BENCHMARK_COMMAND_DOCS:
        text = path.read_text(encoding="utf-8")
        for block in re.findall(r"```(?:bash|powershell)\n(.*?)```", text, re.DOTALL):
            # Join bash `\` and PowerShell backtick line continuations.
            joined = re.sub(r"[ \t]*[\\`]\n[ \t]*", " ", block)
            for line in joined.splitlines():
                match = _BENCH_RUN_RE.match(line.strip())
                if match:
                    argv = shlex.split(line.replace("\\", "/"))[3:]
                    runs.append((path.name, match.group(1), argv))
    return runs


def test_documented_benchmark_run_commands_parse(monkeypatch) -> None:
    """Reproduction commands must pass each harness's own argument parser."""
    import argparse

    runs = _documented_benchmark_runs()
    assert len(runs) >= len(BENCHMARK_COMMAND_DOCS)
    original = argparse.ArgumentParser.parse_args

    def parse_then_stop(self, args=None, namespace=None):
        original(self, args, namespace)
        raise _ParsedOK

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse_then_stop)
    for doc, module_name, argv in runs:
        module = importlib.import_module(module_name)
        monkeypatch.setattr(sys, "argv", [module_name, *argv])
        try:
            module.main()
        except _ParsedOK:
            continue
        except SystemExit as exc:
            raise AssertionError(f"{doc}: {module_name} rejects {argv}") from exc
        raise AssertionError(f"{doc}: {module_name} never parsed its arguments")
