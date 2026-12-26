"""End-to-end verification of Entroly's 5 unified packaging & onboarding surfaces.

Covers:
1. ``entroly-mcp`` zero-Python WASM fallback over real JSON-RPC stdio + fail-closed opt-out.
2. Unified ``entroly init`` (``--client``, ``--profile``, ``--dry-run``, ``--json``, self-check).
3. ``entroly`` npm SDK dual ESM / CommonJS / zero-fs ``./edge`` WebAssembly exports.
4. Focused 7-tool ``minimal`` MCP profile across Python and Node runtimes.
5. Root composite GitHub Action ``action.yml`` and ``scripts/github_action_gate.py``.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import entroly.cli as cli
from entroly.cli_parser import build_cli_parser
from entroly.server import (
    _MINIMAL_MCP_TOOLS,
    _PUBLIC_MCP_TOOLS,
    create_mcp_server,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_action_gate():
    script = ROOT / "scripts" / "github_action_gate.py"
    spec = importlib.util.spec_from_file_location("github_action_gate", script)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── 1. entroly-mcp Zero-Python WASM Fallback ──────────────────────────────


def test_entroly_mcp_falls_back_to_local_wasm_without_python_on_path(tmp_path: Path) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js runtime not installed")

    npm_mcp_dir = ROOT / "entroly" / "npm"
    wasm_dir = ROOT / "entroly-wasm"
    if not (wasm_dir / "pkg" / "entroly_wasm_bg.wasm").is_file():
        pytest.skip("entroly-wasm pkg/ artifact not built in this checkout")

    node_modules = npm_mcp_dir / "node_modules"
    linked = node_modules / "entroly-wasm"
    created = False
    if not linked.exists():
        node_modules.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(linked), str(wasm_dir)],
                check=True,
                capture_output=True,
            )
        else:
            linked.symlink_to(wasm_dir, target_is_directory=True)
        created = True

    try:
        node_dir = str(Path(node).parent)
        requests = "\n".join(
            [
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {},
                            "clientInfo": {"name": "fallback-test", "version": "1.0"},
                        },
                    }
                ),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
            ]
        ) + "\n"

        # Strip PATH down to ONLY Node's directory so `entroly` Python binary is guaranteed ENOENT.
        clean_env = {
            **os.environ,
            "PATH": node_dir,
            "ENTROLY_MCP_PROFILE": "minimal",
            "ENTROLY_DIR": str(tmp_path / ".entroly"),
            "ENTROLY_SOURCE": str(tmp_path),
        }
        clean_env.pop("ENTROLY_MCP_NO_FALLBACK", None)

        proc = subprocess.run(
            [node, str(npm_mcp_dir / "bin" / "entroly-mcp.js")],
            cwd=str(tmp_path),
            env=clean_env,
            input=requests,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert proc.returncode == 0, proc.stderr
        replies = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        init_reply = next(r for r in replies if r["id"] == 1)
        assert init_reply["result"]["serverInfo"]["name"] == "entroly"
        tools_reply = next(r for r in replies if r["id"] == 2)
        assert len(tools_reply["result"]["tools"]) == 7

        # Verify ENTROLY_MCP_NO_FALLBACK=1 fails closed when Python `entroly` is missing.
        strict_proc = subprocess.run(
            [node, str(npm_mcp_dir / "bin" / "entroly-mcp.js")],
            cwd=str(tmp_path),
            env={**clean_env, "ENTROLY_MCP_NO_FALLBACK": "1"},
            input=requests,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert strict_proc.returncode == 1
        assert "neither 'entroly' (Python) nor 'entroly-wasm'" in strict_proc.stderr
    finally:
        if created:
            shutil.rmtree(node_modules, ignore_errors=True)


# ── 2. Unified Python `entroly init` & CLI Flags ──────────────────────────


def test_python_init_explicit_clients_profiles_and_json_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "service.py").write_text("def handler():\n    return 200\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "empty-appdata"))

    # Empty project auto-detection still invents zero clients.
    assert cli._detect_ai_tool()["tools"] == []

    # Explicit `--client claude --profile minimal --json` works without `.claude/` pre-created.
    parser = build_cli_parser(version="1.0.94", wrap_agent_names=lambda: "claude, codex")
    args = parser.parse_args(["init", "--client", "claude", "--profile", "minimal", "--json"])
    cli.cmd_init(args)
    payload = json.loads(capsys.readouterr().out)

    assert payload["client_mode"] == "claude"
    assert payload["profile"] == "minimal"
    assert payload["self_check"]["ok"] is True
    assert payload["configured"][0]["name"] == "Claude Code"

    claude_cfg = json.loads((tmp_path / ".mcp.json").read_text(encoding="utf-8"))
    entry = claude_cfg["mcpServers"]["entroly"]
    assert entry["args"] == ["-m", "entroly.server"]
    assert entry["env"]["ENTROLY_MCP_PROFILE"] == "minimal"
    assert entry["env"]["ENTROLY_SOURCE"] == str(tmp_path.resolve())

    # Now `.mcp.json` exists in project root, so `_detect_ai_tool()` auto-detects Claude Code.
    detected_names = [t["name"] for t in cli._detect_ai_tool()["tools"]]
    assert "Claude Code" in detected_names

    # Explicit `--client vscode` writes VS Code's `servers` + `type: stdio` schema.
    vscode_args = parser.parse_args(["init", "--client", "vscode", "--profile", "public"])
    cli.cmd_init(vscode_args)
    capsys.readouterr()
    vscode_cfg = json.loads((tmp_path / ".vscode" / "mcp.json").read_text(encoding="utf-8"))
    assert vscode_cfg["servers"]["entroly"]["type"] == "stdio"
    assert vscode_cfg["servers"]["entroly"]["env"]["ENTROLY_MCP_PROFILE"] == "public"


# ── 3. Node `entroly` SDK Exports (ESM + CJS + Edge WASM) ─────────────────


def test_node_sdk_exports_esm_cjs_and_zero_fs_edge_wasm() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js runtime not installed")
    if not (ROOT / "entroly-wasm" / "pkg" / "entroly_wasm_bg.wasm").is_file():
        pytest.skip("entroly-wasm pkg/ artifact not built in this checkout")

    pkg = json.loads((ROOT / "entroly" / "npm-alias" / "package.json").read_text(encoding="utf-8"))
    assert pkg["exports"]["."]["import"] == "./index.mjs"
    assert pkg["exports"]["."]["require"] == "./index.js"
    assert pkg["exports"]["./edge"]["import"] == "./edge.mjs"
    assert pkg["exports"]["./edge"]["require"] == "./edge.js"

    proc = subprocess.run(
        [node, str(ROOT / "entroly" / "npm-alias" / "test_sdk_exports.mjs")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"


# ── 4. Focused `minimal` MCP Profile ──────────────────────────────────────


def test_python_minimal_mcp_profile_exposes_focused_7_tool_surface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ENTROLY_DIR", str(tmp_path / ".entroly"))
    monkeypatch.setenv("ENTROLY_MCP_PROFILE", "minimal")

    mcp, _engine = create_mcp_server()
    listed = asyncio.run(mcp.list_tools())
    names = {tool.name for tool in listed}

    assert len(_MINIMAL_MCP_TOOLS) == 7
    assert names == set(_MINIMAL_MCP_TOOLS)
    assert names.issubset(_PUBLIC_MCP_TOOLS)
    for tool in listed:
        assert tool.annotations is not None, f"{tool.name} missing ToolAnnotations"

    # Out-of-profile tools fail closed if invoked directly.
    with pytest.raises(Exception):
        asyncio.run(mcp.call_tool("entroly_dashboard", {}))


# ── 5. Root Composite GitHub Action (`action.yml`) ────────────────────────


def test_root_github_action_schema_and_fail_closed_runner(tmp_path: Path) -> None:
    action = yaml.safe_load((ROOT / "action.yml").read_text(encoding="utf-8"))
    assert action["name"] == "Entroly Context & Verification Gate"
    assert action["runs"]["using"] == "composite"
    for required_input in ("verify-command", "working-directory", "self-check", "entroly-version"):
        assert required_input in action["inputs"]
    for required_output in (
        "verdict",
        "exit-code",
        "self-check",
        "record-id",
        "record-digest",
        "trace-complete",
        "receipt-path",
    ):
        assert required_output in action["outputs"]

    # Ensure action.yml never interpolates `${{ inputs.verify-command }}` inside a `run:` script.
    for step in action["runs"]["steps"]:
        run_block = step.get("run", "")
        assert "inputs.verify-command" not in run_block

    # Prepare an initialized git repo to run `github_action_gate.py` end-to-end.
    repo = tmp_path / "sample-repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    (repo / "check_calc.py").write_text(
        "import sys\nimport calc\nassert calc.add(2, 3) == 5\nassert sys.argv[1] == 'hello world'\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "init",
        ],
        check=True,
    )

    gate = _load_action_gate()
    gh_output = tmp_path / "github_output.txt"
    gh_summary = tmp_path / "github_summary.md"

    # Passing verification command (with quoted argument proving shlex argv safety without shell eval)
    py_exe = sys.executable.replace("\\", "/")
    pass_cmd = f'"{py_exe}" check_calc.py "hello world"'
    base_env = {
        **os.environ,
        "PYTHONPATH": str(ROOT),
        "ENTROLY_DIR": str(tmp_path / "state"),
        "GITHUB_OUTPUT": str(gh_output),
        "GITHUB_STEP_SUMMARY": str(gh_summary),
        "INPUT_WORKING_DIRECTORY": str(repo),
        "INPUT_SELF_CHECK": "false",
        "INPUT_CHECK_NAME": "unit-smoke",
        "INPUT_VERIFY_COMMAND": pass_cmd,
        "INPUT_RECEIPT_DIR": str(tmp_path / "receipts"),
    }

    old_env = os.environ.copy()
    try:
        os.environ.update(base_env)
        rc, receipt = gate.run_gate(base_env)
        # Work Graph records require Rust, even when the command itself passes.
        # Only an absent core is expected here. A broken installation must fail the test.
        if importlib.util.find_spec("entroly_core") is None:
            assert rc != 0, receipt
            assert receipt["verdict"] == "fail"
            assert "requires the native entroly_core extension" in receipt["error"]
            assert receipt["record_id"] == receipt["record_digest"] == ""
            assert receipt["trace_complete"] is False
            assert Path(receipt["receipt_path"]).is_file()
            assert gate.main() == rc
            assert "verdict=fail" in gh_output.read_text(encoding="utf-8").splitlines()
            return

        assert rc == 0, receipt
        assert receipt["verdict"] == "pass"
        assert receipt["record_id"].startswith("evidence:")
        assert receipt["record_digest"].startswith("sha256:")
        assert Path(receipt["receipt_path"]).is_file()

        assert gate.main() == 0
        output_kv = dict(
            line.split("=", 1)
            for line in gh_output.read_text(encoding="utf-8").splitlines()
            if "=" in line
        )
        assert output_kv["verdict"] == "pass"
        assert output_kv["record-id"].startswith("evidence:")
        assert "Entroly Verification Gate" in gh_summary.read_text(encoding="utf-8")

        # Failing command must fail closed with non-zero exit code and verdict=fail.
        fail_env = {
            **base_env,
            "INPUT_VERIFY_COMMAND": f'"{py_exe}" -c "import sys; sys.exit(3)"',
        }
        fail_rc, fail_receipt = gate.run_gate(fail_env)
        assert fail_rc != 0
        assert fail_receipt["verdict"] == "fail"
    finally:
        os.environ.clear()
        os.environ.update(old_env)
