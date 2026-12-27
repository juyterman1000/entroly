"""Security-boundary regressions for the 52-alert CodeQL review."""

from __future__ import annotations

import logging
import os
import re
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from entroly.daemon import EntrolyDaemon
from entroly import dashboard_security as dashboard_security
from entroly.proxy import PromptCompilerProxy
from entroly.session_intelligence import extract_taint_entities
from entroly.vault_time import _try_acquire
from scripts.verify_context_assurance_public import _BadgeParser


@pytest.mark.timeout(2)
def test_entity_extraction_rejects_long_punctuation_without_backtracking():
    assert extract_taint_entities("A-" + "--" * 2000 + "/") == ()


def test_entity_extraction_keeps_paths_and_identifiers():
    entities = extract_taint_entities(
        "src/module.py pkg.api:call imaginary_api_client CacheV2"
    )
    assert entities == ("src/module.py", "pkg.api:call", "imaginary_api_client", "cachev2")
    assert extract_taint_entities("foo/bar/") == ()


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission contract")
def test_vault_lock_is_private_and_exclusive(tmp_path):
    lock = tmp_path / "ledger.lock"
    assert _try_acquire(lock, "owner-one")
    assert stat.S_IMODE(lock.stat().st_mode) == 0o600
    assert not _try_acquire(lock, "owner-two")
    assert lock.read_text().splitlines()[0] == "owner-one"


@pytest.mark.parametrize("source", [
    "https://img.shields.io/pypi/v/entroly",
    "https://lobehub.com/badge/mcp/entroly",
    "https://img.shields.io:443/badge/test",
])
def test_badge_parser_accepts_real_badge_origins(source):
    parser = _BadgeParser()
    parser.feed(f'<a href="https://pypi.org/project/entroly/"><img alt="badge" src="{source}"></a>')
    assert parser.badges == {"badge": "https://pypi.org/project/entroly/"}


@pytest.mark.parametrize("source", [
    "https://img.shields.io.attacker.example/badge/test",
    "https://attacker.example/img.shields.io",
    "https://attacker.example/lobehub.com/badge/test",
    "https://lobehub.com/not-a-badge/test",
    "https://lobehub.com/badge-impersonation/test",
    "https://img.shields.io@attacker.example/test",
    "https://user@img.shields.io/test",
    "https://img.shields.io:444/test",
    "https://img.shields.io:invalid/test",
    "https://[invalid/test",
    "http://img.shields.io/test",
])
def test_badge_parser_rejects_deceptive_or_invalid_origins(source):
    parser = _BadgeParser()
    parser.feed(f'<a href="https://pypi.org/project/entroly/"><img alt="badge" src="{source}"></a>')
    assert parser.badges == {}


def test_unregistered_path_is_rejected_and_cannot_forge_log_lines(tmp_path, monkeypatch, caplog):
    registered = tmp_path / "registered"
    registered.mkdir()
    daemon = EntrolyDaemon.__new__(EntrolyDaemon)
    daemon.state = SimpleNamespace(repos=[SimpleNamespace(path=str(registered))])
    daemon._engine = object()

    def forbidden_index(*args, **kwargs):
        pytest.fail("unregistered path reached the indexer")

    monkeypatch.setattr("entroly.auto_index.auto_index", forbidden_index)
    request = str(registered / ".." / "outside") + "\nFORGED\rentry"
    with caplog.at_level(logging.WARNING):
        assert daemon.reindex_repo(request) is False
    message = caplog.records[-1].getMessage()
    assert "FORGED" in message
    assert "\\n" in message and "\\r" in message
    assert "\n" not in message and "\r" not in message


def test_registered_reindex_passes_only_the_allowlisted_path(tmp_path, monkeypatch):
    repo = tmp_path / "registered"
    repo.mkdir()
    called = []
    monkeypatch.setattr(
        "entroly.auto_index.auto_index",
        lambda engine, path, **kwargs: called.append(path) or {},
    )
    daemon = EntrolyDaemon.__new__(EntrolyDaemon)
    daemon.state = SimpleNamespace(repos=[SimpleNamespace(path=str(repo))])
    daemon._engine = object()
    assert daemon.reindex_repo(str(repo / ".." / "registered"))
    assert called == [str(repo)]


def test_dashboard_errors_cannot_forge_log_lines(caplog):
    def fail():
        raise ValueError("failure\nFORGED\rerror")

    responses = []
    handler = SimpleNamespace(
        path="/api/metrics\nFORGED\rpath",
        _response_started=False,
        _dispatch_get=fail,
        _send_json=lambda status, body: responses.append((status, body)),
    )
    with caplog.at_level(logging.WARNING):
        dashboard_security._ORIGINAL_HANDLER.do_GET(handler)
    message = caplog.records[-1].getMessage()
    assert "\\n" in message and "\\r" in message
    assert "\n" not in message and "\r" not in message
    assert responses[0][0] == 500


@pytest.mark.parametrize("origin", [
    "http://localhost:9378\r\nX-Injected: true",
    "http://localhost:9378\n",
    "http://localhost:9378\t",
    "http://localhost:9378.attacker.example",
    "http://localhost:9999",
    "https://attacker.example",
])
def test_cors_guard_rejects_header_controls_and_untrusted_origins(origin):
    handler = SimpleNamespace(headers={"Origin": origin}, server=SimpleNamespace(server_port=9378))
    assert not dashboard_security._request_origin_is_dashboard(handler)


def test_cors_guard_accepts_the_dashboard_origin():
    handler = SimpleNamespace(
        headers={"Origin": "http://localhost:9378"},
        server=SimpleNamespace(server_port=9378),
    )
    assert dashboard_security._request_origin_is_dashboard(handler)


def test_client_namespaces_are_instance_local_and_do_not_retain_credentials():
    first = PromptCompilerProxy(SimpleNamespace(stats=lambda: {}))
    second = PromptCompilerProxy(SimpleNamespace(stats=lambda: {}))
    credential = "test-only-client-one"
    key = first._client_namespace(credential)
    assert key == first._client_namespace(credential)
    assert key != first._client_namespace("test-only-client-two")
    assert key != second._client_namespace(credential)
    assert credential not in repr(vars(first))
    assert first._client_namespace("") == "_default"


@pytest.mark.parametrize("configured", [False, True])
def test_wrap_hints_never_print_a_provider_credential(monkeypatch, capsys, configured):
    from entroly import cli

    monkeypatch.setattr(cli, "_check_codebase", lambda: True)
    sentinel = "test-only-provider-value-never-print"
    if configured:
        monkeypatch.setenv("OPENAI_API_KEY", sentinel)
    else:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert cli.cmd_wrap(SimpleNamespace(
        agent="codex", agent_args=[], port=9377, dry_run=True, force=False,
    )) == 0
    output = capsys.readouterr().out
    assert sentinel not in output
    if not configured:
        assert "OPENAI_API_KEY" in output
        assert "=..." in output


def test_workflows_declare_read_only_token_permissions():
    root = Path(__file__).resolve().parents[1]
    for name in ("ci.yml", "code-intelligence.yml"):
        workflow = yaml.safe_load((root / ".github/workflows" / name).read_text())
        assert workflow["permissions"] == {"contents": "read"}


def test_third_party_workflow_actions_use_full_commit_pins():
    root = Path(__file__).resolve().parents[1]
    found = 0
    for path in (root / ".github/workflows").glob("*.yml"):
        for ref in re.findall(r"(?m)^\s*(?:-\s*)?uses:\s*([^\s#]+)", path.read_text()):
            if ref.startswith(("./", "actions/", "github/")):
                continue
            found += 1
            assert re.fullmatch(r"[^@]+@[0-9a-f]{40}", ref), (path.name, ref)
    assert found > 0
