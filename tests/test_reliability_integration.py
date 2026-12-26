"""Independent changes of business approval, code, agent and release target."""

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from entroly.independent_verification import VerificationConfig, VerificationSession


def contract(version=1, fee=399):
    return json.dumps(
        {
            "schema": "shipping.v1",
            "revision": version,
            "approved": True,
            "rules": [{"id": "R7", "region": "US", "free_from": 5000, "fee": fee}],
        }
    ).encode()


@pytest.fixture
def project(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    approval = tmp_path / "approved.json"
    approval.write_bytes(contract())
    artifact = work / "prices.json"
    artifact.write_text('{"US":[[0,399],[5000,0]]}')
    monkeypatch.setenv("ENTROLY_SOURCE", str(work))
    monkeypatch.setenv("ENTROLY_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("ENTROLY_MCP_TRANSPORT", "stdio")
    return work, VerificationConfig(approval, artifact)


def accepted(session):
    assert session.run("begin_task")["revision"] == 1
    assert session.run("handoff")["decision"] == "pending"
    result = session.run("verify")
    assert result["decision"] == "accept_within_scope"
    return result


@pytest.mark.parametrize("profile", ["public", "full"])
def test_standard_mcp_three_role_requirement_change(project, monkeypatch, profile):
    from entroly.server import create_mcp_server

    work, config = project
    monkeypatch.setenv("ENTROLY_MCP_PROFILE", profile)
    server, _ = create_mcp_server(verification=config)

    async def run():
        tools = {t.name: t for t in await server.list_tools()}
        assert tools["verify_handoff"].annotations is not None

        async def call(action, **params):
            result = await server.call_tool(
                "verify_handoff", {"action": action, **params}
            )
            items = result[0] if isinstance(result, tuple) else result
            return json.loads(items[0].text)

        await call("begin_task")
        await call("handoff")
        receipt = await call("verify")
        assert receipt["decision"] == "accept_within_scope"
        config.contract.write_bytes(contract(2, 499))
        assert (await call("signoff", receipt_id=receipt["receipt_id"]))[
            "reason"
        ] == "requirements_changed"
        assert (await call("sync_requirements"))["changes"]["changed"] == ["R7"]
        await call("handoff")
        assert (await call("reverify"))["decision"] == "block"
        config.artifact.write_text('{"US":[[0,499],[5000,0]]}')
        await call("handoff")
        latest = await call("verify")
        assert (await call("signoff", receipt_id=latest["receipt_id"]))[
            "decision"
        ] == "accept_within_scope"

    asyncio.run(run())


def test_mcp_no_ambient_grant_or_shared_transport(project, monkeypatch):
    from entroly.server import create_mcp_server, _verification_from_env

    _, config = project
    monkeypatch.setenv("ENTROLY_VERIFICATION_CONTRACT", str(config.contract))
    monkeypatch.delenv("ENTROLY_VERIFICATION_ARTIFACT", raising=False)
    with pytest.raises(ValueError):
        _verification_from_env()
    monkeypatch.setenv("ENTROLY_VERIFICATION_ARTIFACT", str(config.artifact))
    assert _verification_from_env() == config
    for kwargs in ({}, {"verification": config, "allowed_tools": set()}):
        s, _ = create_mcp_server(**kwargs)
        assert "verify_handoff" not in {t.name for t in asyncio.run(s.list_tools())}
    calls = []

    def deny(name):
        calls.append(name)
        raise PermissionError("revoked")

    s, _ = create_mcp_server(
        verification=config, allowed_tools={"verify_handoff"}, authorize_tool=deny
    )
    with pytest.raises(Exception, match="revoked"):
        asyncio.run(s.call_tool("verify_handoff", {"action": "begin_task"}))
    assert calls == ["verify_handoff"]
    monkeypatch.setenv("ENTROLY_MCP_TRANSPORT", "sse")
    with pytest.raises(ValueError):
        create_mcp_server(verification=config)


def test_gate_bound_to_host_receipt_and_exact_bytes(project):
    root, cfg = project
    s = VerificationSession(root, cfg)
    receipt = accepted(s)
    gate = s.acceptance_gate(receipt["receipt_id"], required_capabilities=["test"])
    files = {"prices.json": cfg.artifact.read_text()}
    assert not gate.verify(files).accepted
    decision = gate.verify(files, capabilities=["test"])
    assert decision.accepted and gate.is_current(decision, files)
    assert not gate.verify(
        {"prices.json": files["prices.json"] + " "}, capabilities=["test"]
    ).accepted
    cfg.contract.write_bytes(contract(2, 499))
    assert not gate.is_current(decision, files)
    assert not gate.verify(files, capabilities=["test"]).accepted


def test_old_receipt_invalid_after_task_restart(project):
    s = VerificationSession(*project)
    r = accepted(s)
    s.run("begin_task")
    assert s.run("signoff", r["receipt_id"])["decision"] == "escalate"


def test_release_must_match_all_host_pins(project):
    root, cfg = project
    receipt = accepted(VerificationSession(root, cfg))
    args = [
        sys.executable,
        "-m",
        "entroly.independent_verification",
        "release",
        "--contract",
        str(cfg.contract),
        "--artifact",
        str(cfg.artifact),
    ]
    pins = [
        "--revision",
        "1",
        "--contract-sha256",
        receipt["contract_sha256"],
        "--artifact-sha256",
        receipt["artifact_sha256"],
    ]

    def invoke(p):
        return subprocess.run(
            args + p,
            cwd=root,
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])},
            capture_output=True,
            timeout=25,
        ).returncode

    assert invoke(pins) == 0
    assert invoke([]) == 2
    for index in [1, 3, 5]:
        stale = pins.copy()
        stale[index] = "2"
        assert invoke(stale) == 2
    cfg.artifact.write_text('{"US":[[0,400],[5000,0]]}')
    assert invoke(pins) == 1


def test_approved_source_error_never_uses_cached_pass(project):
    root, cfg = project
    current = [contract()]

    def fetch():
        if not current:
            raise IOError("secret-raw-provider-error")
        return current[0]

    session = VerificationSession(
        root, VerificationConfig(None, cfg.artifact, read_approved=fetch)
    )
    receipt = accepted(session)
    current.clear()
    result = session.run("signoff", receipt["receipt_id"])
    assert result["decision"] == "escalate" and "secret" not in json.dumps(result)
    current.append(contract())
    assert session.run("signoff", receipt["receipt_id"])["decision"] == "escalate"
    current[0] = contract(1, 499)
    assert session.run("sync_requirements")["decision"] == "escalate"
