"""Unit tests for entroly.cli."""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from entroly import cli
from entroly.session_intelligence import (
    HallucinationTaintTracker,
    SessionReceiptChain,
    allocate_session_turn_budget,
)


@pytest.mark.parametrize("output_format", ["json", "markdown"])
def test_optimize_coverage_outputs_the_budgeted_fragments(
    tmp_path, monkeypatch, capsys, output_format
):
    from argparse import ArgumentParser

    from entroly.cli_parser_core import _add_core_commands

    source = tmp_path / "caller.py"
    source.write_text("full unbudgeted file contents", encoding="utf-8")
    fragments = [
        {"source": str(source), "fragment_id": "a", "content": "def execute(): ...", "token_count": 5},
        {"source": str(source), "fragment_id": "b", "content": "execute()\n", "token_count": 3},
    ]
    engine = SimpleNamespace(
        _use_rust=True,
        _rust=SimpleNamespace(export_fragments=lambda: fragments),
        advance_turn=lambda: None,
    )
    monkeypatch.setattr("entroly.server.EntrolyEngine", lambda: engine)
    monkeypatch.setattr("entroly.auto_index.auto_index", lambda _engine: {"status": "skipped", "existing_fragments": 2})
    monkeypatch.setattr(cli, "_resolve_entroly_dir", lambda: tmp_path / ".entroly")

    def select(candidates, *, token_budget, query, coverage_repair):
        assert coverage_repair is True
        assert token_budget == 8
        assert query == "execute"
        return candidates

    monkeypatch.setitem(sys.modules, "entroly.dopt_selector", SimpleNamespace(select=select, _approx_tokens=len))
    parser = ArgumentParser()
    _add_core_commands(parser.add_subparsers())
    args = parser.parse_args([
        "optimize", "--task", "execute", "--budget", "8", "--selector", "dopt-coverage",
        "--format", output_format, "--quiet",
    ])
    cli.cmd_optimize(args)
    emitted = capsys.readouterr().out
    if output_format == "json":
        payload = json.loads(emitted)
        assert payload["tokens_used"] == 8
        assert [part["content"] for part in payload["fragments"]] == [f["content"] for f in fragments]
    else:
        assert "**Files:** 1 | **Tokens:** 8 / 8" in emitted
        assert "def execute(): ..." in emitted and "execute()\n" in emitted
        assert "full unbudgeted file contents" not in emitted


@pytest.mark.parametrize("name", ["billing.py", ".env"])
def test_optimize_snapshot_rereads_from_disk_through_the_secret_guard(
    tmp_path, monkeypatch, capsys, name
):
    """A fragment ending in "..." is re-read from disk for the snapshot.

    The snapshot is made for agent prompts, and the raw re-read put whatever
    the file held into it, credential values included.
    """
    from argparse import ArgumentParser

    from entroly.cli_parser_core import _add_core_commands

    source = tmp_path / name
    source.write_text('API_TOKEN = "Rt5Yu7Io9Pa1Sd3Fg"\ndef settle(): ...\n', encoding="utf-8")
    fragments = [{"source": str(source), "fragment_id": "a", "content": "def settle(): ...", "token_count": 5}]
    engine = SimpleNamespace(
        _use_rust=True,
        _rust=SimpleNamespace(export_fragments=lambda: fragments),
        advance_turn=lambda: None,
    )
    monkeypatch.setattr("entroly.server.EntrolyEngine", lambda: engine)
    monkeypatch.setattr("entroly.auto_index.auto_index", lambda _engine: {"status": "skipped", "existing_fragments": 1})
    monkeypatch.setattr(cli, "_resolve_entroly_dir", lambda: tmp_path / ".entroly")
    monkeypatch.setitem(
        sys.modules,
        "entroly.dopt_selector",
        SimpleNamespace(select=lambda candidates, **_kw: candidates, _approx_tokens=len),
    )
    parser = ArgumentParser()
    _add_core_commands(parser.add_subparsers())
    args = parser.parse_args(["optimize", "--task", "settle", "--selector", "dopt", "--quiet"])
    cli.cmd_optimize(args)
    emitted = capsys.readouterr().out
    assert "Rt5Yu7Io9Pa1Sd3Fg" not in emitted
    if name == "billing.py":
        assert 'API_TOKEN = "[REDACTED:credential_literal]"' in emitted


class _HealthHandler(BaseHTTPRequestHandler):
    payload = b'{"status":"ok"}'

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(self.payload)

    def log_message(self, format, *args):
        pass


def test_free_port_does_not_terminate_existing_listener():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]

        assert cli._free_port(port) is False

        with socket.create_connection(("127.0.0.1", port), timeout=1):
            pass


def test_proxy_identity_probe_requires_entroly_service():
    server = HTTPServer(("127.0.0.1", 0), _HealthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]

    try:
        assert cli._is_entroly_proxy_running(port) is False
        _HealthHandler.payload = b'{"status":"ok","service":"entroly-proxy"}'
        assert cli._is_entroly_proxy_running(port) is True
    finally:
        _HealthHandler.payload = b'{"status":"ok"}'
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)


def test_start_proxy_reports_early_child_exit(tmp_path, monkeypatch, capsys):
    class FakeProc:
        returncode = 7

        def __init__(self, cmd, stdout=None, stderr=None):
            self.cmd = cmd
            if hasattr(stdout, "write"):
                stdout.write(b"proxy boom\n")
                stdout.flush()

        def poll(self):
            return self.returncode

    monkeypatch.setattr(cli, "_ENTROLY_DIR", tmp_path)
    monkeypatch.setattr(cli, "_is_entroly_proxy_running", lambda port: False)
    monkeypatch.setattr(cli, "_free_port", lambda port: True)
    monkeypatch.setattr(cli.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(cli.time, "sleep", lambda _s: None)

    assert cli._start_proxy_if_needed(9451) is False

    out = capsys.readouterr().out
    assert "Proxy exited before becoming healthy" in out
    assert "wrap-proxy-9451.log" in out
    assert "proxy boom" in out


def test_start_proxy_overwrites_stale_log(tmp_path, monkeypatch, capsys):
    class FakeProc:
        returncode = 8

        def __init__(self, cmd, stdout=None, stderr=None):
            if hasattr(stdout, "write"):
                stdout.write(b"fresh failure\n")
                stdout.flush()

        def poll(self):
            return self.returncode

    (tmp_path / "wrap-proxy-9454.log").write_text("old failure\n", encoding="utf-8")
    monkeypatch.setattr(cli, "_ENTROLY_DIR", tmp_path)
    monkeypatch.setattr(cli, "_is_entroly_proxy_running", lambda port: False)
    monkeypatch.setattr(cli, "_free_port", lambda port: True)
    monkeypatch.setattr(cli.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(cli.time, "sleep", lambda _s: None)

    assert cli._start_proxy_if_needed(9454) is False

    out = capsys.readouterr().out
    assert "fresh failure" in out
    assert "old failure" not in out


def test_start_proxy_reports_spawn_failure(tmp_path, monkeypatch, capsys):
    def fail_popen(*_args, **_kwargs):
        raise OSError("spawn denied")

    monkeypatch.setattr(cli, "_ENTROLY_DIR", tmp_path)
    monkeypatch.setattr(cli, "_is_entroly_proxy_running", lambda port: False)
    monkeypatch.setattr(cli, "_free_port", lambda port: True)
    monkeypatch.setattr(cli.subprocess, "Popen", fail_popen)

    assert cli._start_proxy_if_needed(9453) is False

    out = capsys.readouterr().out
    assert "Could not start proxy process" in out
    assert "spawn denied" in out
    assert "wrap-proxy-9453.log" in out


def test_start_proxy_timeout_reports_log_and_terminates(tmp_path, monkeypatch, capsys):
    class FakeProc:
        returncode = None
        terminated = False
        waited = False

        def __init__(self, cmd, stdout=None, stderr=None):
            if hasattr(stdout, "write"):
                stdout.write(b"still loading\n")
                stdout.flush()

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            self.waited = True
            self.returncode = -15
            return self.returncode

    proc_box = {}

    def fake_popen(*args, **kwargs):
        proc = FakeProc(*args, **kwargs)
        proc_box["proc"] = proc
        return proc

    monkeypatch.setattr(cli, "_ENTROLY_DIR", tmp_path)
    monkeypatch.setattr(cli, "_is_entroly_proxy_running", lambda port: False)
    monkeypatch.setattr(cli, "_free_port", lambda port: True)
    monkeypatch.setattr(cli.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(cli.time, "sleep", lambda _s: None)

    assert cli._start_proxy_if_needed(9452) is False

    out = capsys.readouterr().out
    assert "Proxy failed to start on port 9452 within 30s" in out
    assert "wrap-proxy-9452.log" in out
    assert "still loading" in out
    assert proc_box["proc"].terminated is True
    assert proc_box["proc"].waited is True


def test_wrap_print_agents_share_proxy_start_diagnostics(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_check_codebase", lambda: True)
    monkeypatch.setattr(cli, "_start_proxy_if_needed", lambda port: False)

    args = SimpleNamespace(
        agent="cline",
        agent_args=[],
        port=9461,
        dry_run=False,
        force=False,
    )

    assert cli.cmd_wrap(args) == 1

    out = capsys.readouterr().out
    assert "Cline" in out


def test_wrap_cli_agents_share_proxy_start_diagnostics(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_check_codebase", lambda: True)
    monkeypatch.setattr(cli, "_start_proxy_if_needed", lambda port: False)

    args = SimpleNamespace(
        agent="aider",
        agent_args=[],
        port=9462,
        dry_run=False,
        force=False,
    )

    assert cli.cmd_wrap(args) == 1

    out = capsys.readouterr().out
    assert "Aider" in out


def test_wrap_never_retries_user_arguments_through_a_shell(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_check_codebase", lambda: True)
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    monkeypatch.setattr(cli, "_start_proxy_if_needed", lambda port: True)
    monkeypatch.setattr(cli, "_proxy_request_count", lambda port: 0)
    monkeypatch.setattr(cli.shutil, "which", lambda _cmd: "C:/tools/aider.cmd")
    monkeypatch.setattr(cli.os, "name", "nt")

    calls = []

    def fail_direct_launch(cmd, **kwargs):
        calls.append((cmd, kwargs))
        raise PermissionError("shim cannot be executed directly")

    monkeypatch.setattr(cli.subprocess, "run", fail_direct_launch)
    args = SimpleNamespace(
        agent="aider",
        agent_args=["--", "&", "whoami"],
        port=9463,
        dry_run=False,
        force=False,
    )

    assert cli.cmd_wrap(args) == 1
    agent_calls = [call for call in calls if call[0][0] == "C:/tools/aider.cmd"]
    assert len(agent_calls) == 1
    assert all(kwargs.get("shell") is not True for _cmd, kwargs in calls)
    assert "Launch Aider manually" in capsys.readouterr().out


def test_update_check_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv("ENTROLY_ENABLE_UPDATE_CHECK", raising=False)
    monkeypatch.delenv("ENTROLY_DISABLE_UPDATE_CHECK", raising=False)

    def fail_if_started(*args, **kwargs):
        raise AssertionError("default CLI startup must not start a network thread")

    monkeypatch.setattr(threading, "Thread", fail_if_started)
    cli._check_for_update()


def test_update_check_explicit_disable_overrides_opt_in(monkeypatch):
    monkeypatch.setenv("ENTROLY_ENABLE_UPDATE_CHECK", "1")
    monkeypatch.setenv("ENTROLY_DISABLE_UPDATE_CHECK", "1")

    def fail_if_started(*args, **kwargs):
        raise AssertionError("disabled update check must not start a network thread")

    monkeypatch.setattr(threading, "Thread", fail_if_started)
    cli._check_for_update()


def test_update_check_can_be_explicitly_enabled(monkeypatch):
    monkeypatch.setenv("ENTROLY_ENABLE_UPDATE_CHECK", "1")
    monkeypatch.delenv("ENTROLY_DISABLE_UPDATE_CHECK", raising=False)
    monkeypatch.setattr(cli, "_ENTROLY_DIR", Path("missing-update-cache"))
    started = []

    class FakeThread:
        def __init__(self, *, target, daemon):
            assert callable(target)
            assert daemon is True

        def start(self):
            started.append(True)

    monkeypatch.setattr(threading, "Thread", FakeThread)
    cli._check_for_update()

    assert started == [True]


def test_upstream_probe_is_opt_in(monkeypatch):
    monkeypatch.delenv("ENTROLY_CHECK_UPSTREAM", raising=False)
    assert cli._should_check_upstream() is False

    monkeypatch.setenv("ENTROLY_CHECK_UPSTREAM", "1")
    assert cli._should_check_upstream() is True


def test_resolve_entroly_dir_falls_back_when_home_unwritable(tmp_path, monkeypatch):
    bad_home = tmp_path / "not-a-dir"
    bad_home.write_text("blocks mkdir", encoding="utf-8")
    monkeypatch.delenv("ENTROLY_DIR", raising=False)
    monkeypatch.setattr(cli.Path, "home", lambda: bad_home)

    resolved = cli._resolve_entroly_dir()

    assert resolved != bad_home / ".entroly"
    assert resolved.exists()


def test_wrap_claude_subscription_dry_run_is_success(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(cli, "_check_codebase", lambda: True)

    args = SimpleNamespace(
        agent="claude",
        agent_args=[],
        port=None,
        dry_run=True,
        force=False,
    )

    assert cli.cmd_wrap(args) == 0
    out = capsys.readouterr().out
    assert "claude mcp add entroly -- entroly" in out


def test_audit_command_renders_session_chain_and_taint(tmp_path, capsys):
    chain = SessionReceiptChain(session_id="agent-session-abc123")
    decision = allocate_session_turn_budget(
        total_budget=100_000,
        turn_index=0,
        policy="flat",
    )
    chain.append(
        {"receipt_id": "external-1", "query": "inspect", "token_budget": 2048},
        budget_decision=decision,
        created_at=1.0,
    )
    chain.append(
        {"receipt_id": "external-2", "query": "fix", "token_budget": 1024},
        created_at=2.0,
    )
    chain_path = chain.write_json(tmp_path / "session_chain.json")

    tracker = HallucinationTaintTracker(risk_half_life_turns=1000.0)
    tracker.observe_witness(
        turn_index=3,
        receipt_id="external-3",
        witness_result={
            "certificates": [
                {
                    "claim_text": "Call imaginary_api_client before deployment",
                    "label": "unsupported",
                    "risk": 0.92,
                }
            ]
        },
    )
    tracker.observe_turn(
        turn_index=4,
        receipt_id="external-4",
        response="imaginary_api_client appeared again",
    )
    taint_path = tracker.write_json(tmp_path / "session_taint.json")

    rc = cli.cmd_audit(
        SimpleNamespace(
            session_chain=str(chain_path),
            taint=str(taint_path),
            json=False,
        )
    )

    assert rc == 0
    out = capsys.readouterr().out
    assert "Session: agent-session-abc123" in out
    assert "Chain integrity: VALID" in out
    assert "Article 12 logging evidence: FULL" in out
    assert "Budget hotspot: turn 0 used" in out
    assert "Turn budget ledger:" in out
    assert "Context poisoning trail:" in out
    assert "WITNESS flagged: imaginary_api_client" in out
    assert "propagation detected" in out


def test_audit_command_emits_json_with_cost_attribution(tmp_path, capsys):
    chain = SessionReceiptChain(session_id="agent-session-json")
    decision = allocate_session_turn_budget(
        total_budget=100_000,
        turn_index=0,
        policy="flat",
    )
    chain.append(
        {"receipt_id": "external-1", "query": "inspect", "token_budget": 2048},
        budget_decision=decision,
        created_at=1.0,
    )
    chain_path = chain.write_json(tmp_path / "session_chain.json")

    rc = cli.cmd_audit(
        SimpleNamespace(
            session_chain=str(chain_path),
            taint=None,
            json=True,
            input_price_per_million=6.0,
            max_turns=20,
        )
    )

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["session_id"] == "agent-session-json"
    assert payload["chain_integrity"] == "VALID"
    assert payload["article_12_logging_evidence"] == "full"
    assert payload["budget"]["estimated_input_cost_usd"] > 0
    assert payload["budget"]["peak_turn"]["turn_index"] == 0
    assert payload["budget"]["turns"][0]["query"] == "inspect"
    assert payload["budget"]["consumed_tokens"] == payload["budget"]["turns"][0]["consumed_tokens"]


def test_audit_command_reports_invalid_json(tmp_path, capsys):
    chain_path = tmp_path / "session_chain.json"
    chain_path.write_text("{not-json", encoding="utf-8")

    rc = cli.cmd_audit(
        SimpleNamespace(
            session_chain=str(chain_path),
            taint=None,
            json=False,
            input_price_per_million=0.0,
            max_turns=20,
        )
    )

    assert rc == 1
    assert "Session chain is not valid JSON" in capsys.readouterr().err


def test_audit_command_reports_auto_discovered_invalid_taint_json(tmp_path, capsys):
    chain = SessionReceiptChain(session_id="invalid-taint")
    chain.append({"receipt_id": "external-1", "query": "inspect"}, created_at=1.0)
    chain_path = chain.write_json(tmp_path / "session_chain.json")
    (tmp_path / "session_taint.json").write_text("{not-json", encoding="utf-8")

    rc = cli.cmd_audit(
        SimpleNamespace(
            session_chain=str(chain_path),
            taint=None,
            json=False,
            input_price_per_million=0.0,
            max_turns=20,
        )
    )

    assert rc == 1
    assert "Taint tracker is not valid JSON" in capsys.readouterr().err


def test_audit_article_12_evidence_levels_minimal_and_partial(tmp_path, capsys):
    minimal = SessionReceiptChain(session_id="minimal")
    minimal.append({"receipt_id": "external-1"}, created_at=1.0)
    minimal_path = minimal.write_json(tmp_path / "minimal.json")

    rc = cli.cmd_audit(
        SimpleNamespace(
            session_chain=str(minimal_path),
            taint=None,
            json=True,
            input_price_per_million=0.0,
            max_turns=20,
        )
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["article_12_logging_evidence"] == "minimal"

    partial = SessionReceiptChain(session_id="partial")
    partial.append({"receipt_id": "external-1", "query": "inspect"}, created_at=1.0)
    partial_path = partial.write_json(tmp_path / "partial.json")

    rc = cli.cmd_audit(
        SimpleNamespace(
            session_chain=str(partial_path),
            taint=None,
            json=True,
            input_price_per_million=0.0,
            max_turns=20,
        )
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["article_12_logging_evidence"] == "partial"


def test_audit_article_12_evidence_level_needs_review_for_invalid_chain(tmp_path, capsys):
    chain = SessionReceiptChain(session_id="tampered")
    chain.append({"receipt_id": "external-1", "query": "inspect"}, created_at=1.0)
    payload = chain.as_dict()
    payload["links"][0]["receipt_hash"] = "0" * 64
    chain_path = tmp_path / "tampered_chain.json"
    chain_path.write_text(json.dumps(payload), encoding="utf-8")

    rc = cli.cmd_audit(
        SimpleNamespace(
            session_chain=str(chain_path),
            taint=None,
            json=True,
            input_price_per_million=0.0,
            max_turns=20,
        )
    )

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["chain_integrity"] == "INVALID"
    assert payload["article_12_logging_evidence"] == "needs_review"


def test_audit_command_reports_formatting_failure(tmp_path, monkeypatch, capsys):
    chain = SessionReceiptChain(session_id="format-failure")
    chain.append({"receipt_id": "external-1", "query": "inspect"}, created_at=1.0)
    chain_path = chain.write_json(tmp_path / "session_chain.json")

    def fail_format(*_args, **_kwargs):
        raise ValueError("missing expected audit field")

    monkeypatch.setattr(cli, "_format_session_audit", fail_format)

    rc = cli.cmd_audit(
        SimpleNamespace(
            session_chain=str(chain_path),
            taint=None,
            json=False,
            input_price_per_million=0.0,
            max_turns=20,
        )
    )

    assert rc == 1
    assert "Could not format audit report" in capsys.readouterr().err


def test_telemetry_command_reports_removal_and_purges_leftovers(
    tmp_path, monkeypatch, capsys,
):
    monkeypatch.setenv("ENTROLY_DIR", str(tmp_path))
    (tmp_path / "telemetry.json").write_text("{}", encoding="utf-8")
    (tmp_path / "product-telemetry.jsonl").write_text("{}\n", encoding="utf-8")
    keep = tmp_path / "unrelated.json"
    keep.write_text("{}", encoding="utf-8")

    rc = cli.cmd_telemetry(SimpleNamespace(action="on", json_output=False))

    output = capsys.readouterr().out
    assert rc == 0
    assert "Product telemetry has been removed" in output
    assert not (tmp_path / "telemetry.json").exists()
    assert not (tmp_path / "product-telemetry.jsonl").exists()
    assert keep.exists()


def test_telemetry_command_json_status_is_always_disabled(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ENTROLY_DIR", str(tmp_path))

    rc = cli.cmd_telemetry(SimpleNamespace(action="status", json_output=True))

    report = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert report["enabled"] is False
    assert report["removed"] is True
    assert report["upload_configured"] is False


def _uninstall_args(**overrides):
    values = {"dry_run": False, "yes": True}
    values.update(overrides)
    return SimpleNamespace(**values)


def test_uninstall_dry_run_never_purges_or_executes(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ENTROLY_DIR", str(tmp_path))
    leftover = tmp_path / "telemetry.json"
    leftover.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("dry run must not invoke pip"),
    )

    rc = cli.cmd_uninstall(_uninstall_args(dry_run=True))

    assert rc == 0
    assert "Dry run: nothing was uninstalled" in capsys.readouterr().out
    assert leftover.exists()


def test_uninstall_purges_local_telemetry_and_runs_pip_without_network(
    tmp_path, monkeypatch,
):
    import socket

    monkeypatch.setenv("ENTROLY_DIR", str(tmp_path))
    (tmp_path / "telemetry.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        socket, "create_connection",
        lambda *_a, **_k: pytest.fail("uninstall must not open a network connection"),
    )
    commands = []
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda command, check: commands.append((command, check))
        or SimpleNamespace(returncode=0),
    )

    rc = cli.cmd_uninstall(_uninstall_args())

    assert rc == 0
    assert commands[0][0][-3:] == ["uninstall", "entroly", "-y"]
    assert not (tmp_path / "telemetry.json").exists()


@pytest.fixture
def chdir_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_detect_project_type_unknown(chdir_tmp):
    result = cli._detect_project_type()
    assert result["primary"] == "unknown"
    assert result["languages"] == ["unknown"]
    assert result["frameworks"] == []
    assert result["name"] == chdir_tmp.name


def test_detect_project_type_python(chdir_tmp):
    (chdir_tmp / "pyproject.toml").write_text("[project]\nname='x'\n")
    result = cli._detect_project_type()
    assert "python" in result["languages"]
    assert result["primary"] == "python"


def test_detect_project_type_rust_and_go(chdir_tmp):
    (chdir_tmp / "Cargo.toml").write_text("[package]\n")
    (chdir_tmp / "go.mod").write_text("module x\n")
    result = cli._detect_project_type()
    assert "rust" in result["languages"]
    assert "go" in result["languages"]


def test_detect_project_type_react_via_package_json(chdir_tmp):
    (chdir_tmp / "package.json").write_text(json.dumps({
        "dependencies": {"react": "^18.0.0", "express": "^4.0.0"},
    }))
    result = cli._detect_project_type()
    assert "javascript" in result["languages"]
    assert "React" in result["frameworks"]
    assert "Express" in result["frameworks"]


def test_detect_project_type_nextjs_suppresses_react(chdir_tmp):
    (chdir_tmp / "next.config.js").write_text("module.exports={}")
    (chdir_tmp / "package.json").write_text(json.dumps({
        "dependencies": {"react": "^18.0.0"},
    }))
    result = cli._detect_project_type()
    assert "Next.js" in result["frameworks"]
    assert "React" not in result["frameworks"]


def test_detect_project_type_handles_malformed_package_json(chdir_tmp):
    (chdir_tmp / "package.json").write_text("{not valid json")
    result = cli._detect_project_type()
    assert "javascript" in result["languages"]
    assert result["frameworks"] == []
