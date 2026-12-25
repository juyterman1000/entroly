"""TDD tests for finite-complete rbac.v1 and state_machine.v1 independent verification."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import socket
import subprocess
import sys

import pytest

from entroly.independent_verification import (
    VerificationConfig,
    VerificationSession,
    check_once,
)


def _write(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj), encoding="utf-8")


def _rbac_contract(rev: int = 1) -> dict:
    return {
        "schema": "rbac.v1",
        "revision": rev,
        "approved": True,
        "roles": ["viewer", "editor", "admin"],
        "resources": ["invoice", "audit_log"],
        "actions": ["read", "write", "delete"],
        "rules": [
            {"id": "R1", "role": "viewer", "resource": "invoice", "allow": ["read"]},
            {
                "id": "R2",
                "role": "editor",
                "resource": "invoice",
                "allow": ["read", "write"],
            },
            {
                "id": "R3",
                "role": "admin",
                "resource": "invoice",
                "allow": ["read", "write", "delete"],
            },
            {"id": "R4", "role": "admin", "resource": "audit_log", "allow": ["read"]},
        ],
    }


def _rbac_artifact() -> dict:
    return {
        "viewer": {"invoice": ["read"], "audit_log": []},
        "editor": {"invoice": ["read", "write"], "audit_log": []},
        "admin": {"invoice": ["read", "write", "delete"], "audit_log": ["read"]},
    }


def _sm_contract(rev: int = 1) -> dict:
    return {
        "schema": "state_machine.v1",
        "revision": rev,
        "approved": True,
        "states": ["draft", "paid", "shipped", "cancelled"],
        "events": ["pay", "ship", "cancel"],
        "initial": "draft",
        "terminal": ["shipped", "cancelled"],
        "rules": [
            {
                "id": "R1",
                "from_state": "draft",
                "transitions": {"pay": "paid", "cancel": "cancelled"},
            },
            {
                "id": "R2",
                "from_state": "paid",
                "transitions": {"ship": "shipped", "cancel": "cancelled"},
            },
        ],
    }


def _sm_artifact() -> dict:
    return {
        "initial": "draft",
        "transitions": {
            "draft": {"pay": "paid", "cancel": "cancelled"},
            "paid": {"ship": "shipped", "cancel": "cancelled"},
            "shipped": {},
            "cancelled": {},
        },
    }


def test_rbac_exhaustive_matrix_blocks_escalation_cross_resource_and_default_deny(
    tmp_path: Path,
) -> None:
    root = tmp_path / "rbac_proj"
    root.mkdir()
    cfg = VerificationConfig(tmp_path / "approved_rbac.json", root / "rbac.json")
    _write(cfg.contract, _rbac_contract())
    _write(cfg.artifact, _rbac_artifact())

    ok = check_once(root, cfg)
    assert ok["decision"] == "accept_within_scope"
    assert ok["schema"] == "entroly.rbac-verification.v1"
    # Exhaustive finite universe: 3 roles * 2 resources * 3 actions == 18 probes
    assert ok["checks"] == 18
    assert ok["probe_order"] == [
        "grants",
        "escalation",
        "cross_resource",
        "default_deny",
    ]

    # 1. Privilege escalation: viewer granted 'write' on invoice (action allowed to editor/admin)
    esc = _rbac_artifact()
    esc["viewer"]["invoice"] = ["read", "write"]
    _write(cfg.artifact, esc)
    r_esc = check_once(root, cfg)
    assert r_esc["decision"] == "block"
    finding_esc = next(r["finding"] for r in r_esc["rules"] if r["finding"])
    assert finding_esc["family"] == "escalation"
    assert "action" not in finding_esc  # withheld unless disclose=True
    disclosed = check_once(root, replace(cfg, disclose=True))
    d_find = next(r["finding"] for r in disclosed["rules"] if r["finding"])
    assert (d_find["role"], d_find["resource"], d_find["action"]) == (
        "viewer",
        "invoice",
        "write",
    )

    # 2. Cross-resource horizontal bleed: editor granted 'read' on audit_log
    cross = _rbac_artifact()
    cross["editor"]["audit_log"] = ["read"]
    _write(cfg.artifact, cross)
    r_cross = check_once(root, cfg)
    assert r_cross["decision"] == "block"
    finding_cross = next(r["finding"] for r in r_cross["rules"] if r["finding"])
    assert finding_cross["family"] == "cross_resource"

    # 3. Default-deny violation: admin granted 'delete' on audit_log (granted to nobody on audit_log)
    deny = _rbac_artifact()
    deny["admin"]["audit_log"] = ["read", "delete"]
    _write(cfg.artifact, deny)
    r_deny = check_once(root, cfg)
    assert r_deny["decision"] == "block"
    finding_deny = next(r["finding"] for r in r_deny["rules"] if r["finding"])
    assert finding_deny["family"] == "default_deny"

    # 4. Undeclared role or malformed duplicate keys fail closed
    extra = _rbac_artifact()
    extra["superadmin"] = {"invoice": ["read"]}
    _write(cfg.artifact, extra)
    r_extra = check_once(root, cfg)
    assert r_extra["decision"] == "block" and r_extra["unexpected_regions"] == 1

    cfg.artifact.write_bytes(b'{"viewer":{"invoice":["read"]},"viewer":{}}')
    assert check_once(root, cfg)["decision"] == "escalate"


def test_rbac_wsgi_check_and_closed_probe_order_promotion_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def block_io(*_a, **_kw):
        pytest.fail("unexpected external socket or subprocess")

    monkeypatch.setattr(socket.socket, "connect", block_io)
    monkeypatch.setattr(subprocess, "Popen", block_io)

    root = tmp_path / "rbac_learn"
    root.mkdir()
    roles = [f"role_{i}" for i in range(6)]
    resources = [f"res_{j}" for j in range(4)]
    actions = ["read", "write", "purge"]
    contract = {
        "schema": "rbac.v1",
        "revision": 1,
        "approved": True,
        "roles": roles,
        "resources": resources,
        "actions": actions,
        "rules": [
            {"id": f"R{i + 1}", "role": r, "resource": "res_0", "allow": ["read"]}
            for i, r in enumerate(roles)
        ],
    }
    base_art = {
        r: {res: (["read"] if res == "res_0" else []) for res in resources}
        for r in roles
    }
    cfg = VerificationConfig(
        tmp_path / "approved_learn.json",
        root / "rbac.json",
        learn=True,
    )
    _write(cfg.contract, contract)

    session = VerificationSession(root, cfg)

    def run_verify(art: dict) -> dict:
        _write(cfg.artifact, art)
        assert session.run("begin_task")["decision"] == "pending"
        assert session.run("handoff")["decision"] == "pending"
        return session.run("verify")

    # 16 distinct default_deny violations (ungranted 'purge' on res_1..res_3 across roles)
    pairs = [(r, res) for r in roles for res in resources[1:]]
    for idx in range(16):
        r_name, res_name = pairs[idx]
        mutated = json.loads(json.dumps(base_art))
        mutated[r_name][res_name] = ["purge"]
        rec = run_verify(mutated)
        assert rec["decision"] == "block"
        assert rec["learning"]["generations"] == int(idx == 15)

    assert session.scheduler.status()["order"][0] == "default_deny"
    # 17th default_deny violation is now caught in the first probe family!
    r17, res17 = pairs[16]
    mut17 = json.loads(json.dumps(base_art))
    mut17[r17][res17] = ["purge"]
    fast = run_verify(mut17)
    assert fast["probe_order"][0] == "default_deny"
    f17 = next(r["finding"] for r in fast["rules"] if r["finding"])
    assert f17["family"] == "default_deny"

    # Regression on 'grants' triggers immediate rollback to fixed order
    broken_grant = json.loads(json.dumps(base_art))
    broken_grant["role_0"]["res_0"] = []
    rolled = run_verify(broken_grant)
    assert rolled["decision"] == "block"
    assert rolled["learning"]["rollbacks"] == 1
    assert session.scheduler.status()["order"][0] == "grants"

    # Optional WSGI /check adapter verification
    def make_wsgi(raw: bytes):
        parsed = json.loads(raw)

        def app(env, start):
            assert env["PATH_INFO"] == "/check"
            params = dict(p.split("=", 1) for p in env["QUERY_STRING"].split("&"))
            allowed = params["action"] in parsed.get(params["role"], {}).get(
                params["resource"], []
            )
            start("200 OK", [])
            return [json.dumps({"allow": allowed}).encode("utf-8")]

        return app

    wsgi_cfg = replace(
        cfg, app_factory=make_wsgi, environment="rbac-wsgi-v1", learn=False
    )
    _write(cfg.artifact, base_art)
    wsgi_res = check_once(root, wsgi_cfg)
    assert wsgi_res["decision"] == "accept_within_scope"
    assert wsgi_res["scope"] == "rbac_and_sampled_api"


def test_state_machine_exhaustive_transitions_terminal_locks_and_cli_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "sm_proj"
    root.mkdir()
    cfg = VerificationConfig(tmp_path / "approved_sm.json", root / "workflow.json")
    _write(cfg.contract, _sm_contract())
    _write(cfg.artifact, _sm_artifact())

    ok = check_once(root, cfg)
    assert ok["decision"] == "accept_within_scope"
    assert ok["schema"] == "entroly.state-machine-verification.v1"
    # 1 initial-state check + 4 states * 3 events == 13 exhaustive checks
    assert ok["checks"] == 13
    assert ok["probe_order"] == [
        "valid_transitions",
        "terminal_locks",
        "forbidden_shortcuts",
        "illegal_events",
    ]

    # 1. Terminal resurrection violation: cancelled --pay--> paid
    resurrect = _sm_artifact()
    resurrect["transitions"]["cancelled"] = {"pay": "paid"}
    _write(cfg.artifact, resurrect)
    r_term = check_once(root, cfg)
    assert r_term["decision"] == "block"
    f_term = next(r["finding"] for r in r_term["rules"] if r["finding"])
    assert f_term["family"] == "terminal_locks"

    # 2. Forbidden shortcut violation: draft --ship--> shipped (skipping paid)
    shortcut = _sm_artifact()
    shortcut["transitions"]["draft"]["ship"] = "shipped"
    _write(cfg.artifact, shortcut)
    r_short = check_once(root, cfg)
    assert r_short["decision"] == "block"
    f_short = next(r["finding"] for r in r_short["rules"] if r["finding"])
    assert f_short["family"] == "forbidden_shortcuts"

    # 3. CLI check gate exits 1 on violation, 0 on valid artifact
    env = {"PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    for k in ("SYSTEMROOT", "PATH", "TEMP", "TMP"):
        if k in __import__("os").environ:
            env[k] = __import__("os").environ[k]
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "entroly.independent_verification",
        "check",
        "--contract",
        "../approved_sm.json",
        "--artifact",
        "workflow.json",
    ]
    p_fail = subprocess.run(cmd, cwd=root, env=env, capture_output=True, timeout=30)
    assert p_fail.returncode == 1
    _write(cfg.artifact, _sm_artifact())
    p_pass = subprocess.run(cmd, cwd=root, env=env, capture_output=True, timeout=30)
    assert p_pass.returncode == 0
    assert json.loads(p_pass.stdout)["decision"] == "accept_within_scope"

    # 4. Switching contract schema across revisions resets scheduler with new domain families
    s = VerificationSession(root, replace(cfg, learn=True))
    assert s.run("begin_task")["learning"]["order"][0] == "valid_transitions"
    _write(cfg.contract, _rbac_contract(rev=2))
    synced = s.run("sync_requirements")
    assert synced["revision"] == 2
    assert synced["learning"]["order"] == [
        "grants",
        "escalation",
        "cross_resource",
        "default_deny",
    ]
