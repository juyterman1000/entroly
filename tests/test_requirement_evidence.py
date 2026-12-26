"""Business requirements remain mandatory outside compressed model context."""

from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from entroly.independent_verification import (
    VerificationConfig,
    VerificationSession,
    check_once,
)
from entroly.requirement_evidence import compress_approved_source

ROOT = Path(__file__).resolve().parents[1]
EXCLUSION = "Gift card purchases are excluded from all seasonal discounts."
CONTROL = "Seasonal discounts apply to ordinary purchases."


def span(raw, sentence):
    fragment = sentence.encode()
    i = raw.index(fragment)
    return dict(
        byte_start=i,
        byte_end=i + len(fragment),
        source_sha256="sha256:" + sha256(raw).hexdigest(),
        fragment_sha256="sha256:" + sha256(fragment).hexdigest(),
    )


@pytest.fixture
def checkout(tmp_path):
    work = tmp_path / "checkout"
    work.mkdir()
    rows = ["INFO processing order in default region"] * 500
    rows[0] = "Approved café policy"
    rows[250] = EXCLUSION
    rows[300] = CONTROL
    rows[415] = "ERROR inventory request timed out"
    raw = "\n".join(rows).encode()
    source = tmp_path / "policy.txt"
    source.write_bytes(raw)
    contract = tmp_path / "approved.json"
    contract.write_text(
        json.dumps(
            dict(
                approved=True,
                revision=1,
                schema="rbac.v1",
                roles=["buyer"],
                resources=["gift_card", "ordinary"],
                actions=["discount"],
                rules=[
                    dict(id="R1", role="buyer", resource="gift_card", allow=[]),
                    dict(
                        id="R2", role="buyer", resource="ordinary", allow=["discount"]
                    ),
                ],
                evidence={"R1": span(raw, EXCLUSION), "R2": span(raw, CONTROL)},
            )
        )
    )
    artifact = work / "checkout.json"
    artifact.write_text('{"buyer":{"gift_card":[],"ordinary":["discount"]}}')
    return work, VerificationConfig(contract, artifact, evidence_source=source)


def test_discount_exception_survives_and_is_independently_checked(checkout):
    root, cfg = checkout
    protected = compress_approved_source(
        cfg.contract.read_bytes(),
        cfg.evidence_source.read_bytes(),
        query="review checkout",
        budget_tokens=256,
    )
    assert protected.changed
    for line in (EXCLUSION, CONTROL, "ERROR inventory request timed out"):
        assert line in protected.compressed
    assert protected.receipt.anchors_preserved["mandatory"] == 2
    before = set(root.parent.rglob("*"))
    good = check_once(root, cfg)
    assert good["decision"] == "accept_within_scope"
    assert good["coverage"] == dict(mandatory=2, verified=2, source_bound=True)
    cfg.artifact.write_text(
        '{"buyer":{"gift_card":["discount"],"ordinary":["discount"]}}'
    )
    bad = check_once(root, cfg)
    assert bad["decision"] == "block" and bad["coverage"]["verified"] == 1
    assert EXCLUSION not in json.dumps(bad)
    assert set(root.parent.rglob("*")) == before


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "extra",
        "digest",
        "offset",
        "legacy",
        "source",
        "bool",
        "split_utf8",
        "empty",
    ],
)
def test_every_rule_needs_valid_exact_byte_evidence(checkout, fault):
    root, cfg = checkout
    doc = json.loads(cfg.contract.read_bytes())
    rows = doc["evidence"]
    row = rows["R1"]
    if fault == "missing":
        del rows["R2"]
    if fault == "extra":
        rows["R3"] = row
    if fault == "digest":
        row["fragment_sha256"] = "sha256:" + "0" * 64
    if fault == "source":
        row["source_sha256"] = "sha256:" + "0" * 64
    if fault == "offset":
        row["byte_start"] += 1
    if fault == "legacy":
        del row["fragment_sha256"]
    if fault == "bool":
        row["byte_start"] = True
    if fault == "empty":
        row["byte_end"] = row["byte_start"]
    if fault == "split_utf8":
        raw = cfg.evidence_source.read_bytes()
        row["byte_start"] = raw.index("é".encode()) + 1
        row["fragment_sha256"] = (
            "sha256:" + sha256(raw[row["byte_start"] : row["byte_end"]]).hexdigest()
        )
    cfg.contract.write_text(json.dumps(doc))
    assert check_once(root, cfg)["decision"] == "escalate"
    with pytest.raises(ValueError):
        compress_approved_source(
            cfg.contract.read_bytes(), cfg.evidence_source.read_bytes()
        )


def test_no_detached_evidence_or_silent_downgrade(checkout):
    root, cfg = checkout
    assert (
        check_once(root, replace(cfg, evidence_source=None))["decision"] == "escalate"
    )
    assert (
        check_once(root, replace(cfg, evidence_source=cfg.artifact))["decision"]
        == "escalate"
    )
    doc = json.loads(cfg.contract.read_bytes())
    del doc["evidence"]
    cfg.contract.write_text(json.dumps(doc))
    assert check_once(root, cfg)["decision"] == "escalate"


def test_changed_source_revokes_handoff_and_signoff(checkout):
    root, cfg = checkout
    session = VerificationSession(root, cfg)
    for action in ("begin_task", "handoff", "verify"):
        result = session.run(action)
    token = result["receipt_id"]
    gate = session.acceptance_gate(token)
    files = {cfg.artifact.name: cfg.artifact.read_text()}
    auth = gate.verify(files)
    assert auth.accepted
    original = cfg.evidence_source.read_bytes()
    # A change even outside a selected passage invalidates the approved source.
    cfg.evidence_source.write_bytes(original + b" ")
    assert not gate.is_current(auth, files)
    assert session.run("signoff", token)["decision"] == "escalate"
    cfg.evidence_source.write_bytes(original)
    assert session.run("signoff", token)["decision"] == "escalate"


@pytest.mark.parametrize(
    "fault", ["missing", "duplicate", "unknown", "unchecked", "incomplete"]
)
def test_shortened_oracle_report_cannot_pass(checkout, fault):
    session = VerificationSession(*checkout)
    session.run("begin_task")
    session.run("handoff")
    evaluate = session.domain.evaluate

    def injected(*args, **kwargs):
        report, row, defect, complete = evaluate(*args, **kwargs)
        rows = report["rules"]
        if fault == "missing":
            rows.pop()
        if fault == "duplicate":
            rows[1] = rows[0]
        if fault == "unknown":
            rows[0]["status"] = "pending"
        if fault == "unchecked":
            rows[0]["checks"] = 0
        if fault == "incomplete":
            complete = False
        return report, row, defect, complete

    session.domain = replace(session.domain, evaluate=injected)
    assert session.run("verify")["decision"] == "escalate"


def test_summary_hides_source_and_matches_host_pins(checkout):
    root, cfg = checkout
    r = check_once(root, cfg)
    args = [
        sys.executable,
        "-m",
        "entroly.independent_verification",
        "release",
        "--summary",
        "--contract",
        str(cfg.contract),
        "--artifact",
        str(cfg.artifact),
        "--evidence-source",
        str(cfg.evidence_source),
        "--revision",
        "1",
        "--contract-sha256",
        r["contract_sha256"],
        "--artifact-sha256",
        r["artifact_sha256"],
    ]

    def invoke():
        return subprocess.run(
            args,
            cwd=root,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True,
            timeout=25,
        )

    proc = invoke()
    assert proc.returncode == 0
    assert json.loads(proc.stdout) == {
        "decision": "accept_within_scope",
        "coverage": r["coverage"],
    }
    cfg.evidence_source.unlink()
    assert invoke().returncode == 2


def test_completion_hooks_share_the_same_private_launcher(checkout):
    launcher = ROOT / "hooks/verify-completion.mjs"
    for plugin, event in [
        (".", "Stop"),
        ("integrations/codex/entroly", "Stop"),
        ("entroly/npm-alias", "Stop"),
        ("integrations/gemini/entroly", "AfterAgent"),
    ]:
        base = ROOT / plugin / "hooks"
        hook = json.loads((base / "hooks.json").read_bytes())["hooks"][event][0][
            "hooks"
        ][0]
        assert launcher.name in hook["command"]
        assert launcher.read_bytes() == (base / launcher.name).read_bytes()
    if not shutil.which("node"):
        pytest.skip("Node is required for the plugin smoke test")
    root, cfg = checkout
    env = dict(os.environ)
    env.pop("ENTROLY_VERIFY_ON_STOP", None)

    def run():
        r = subprocess.run(
            ["node", str(launcher)],
            input=b"private unparseable prompt",
            cwd=root,
            env=env,
            capture_output=True,
            check=True,
            timeout=20,
        )
        assert not r.stderr and b"private" not in r.stdout
        return json.loads(r.stdout)

    assert run() == {}
    env.update(
        ENTROLY_VERIFY_ON_STOP="1",
        ENTROLY_SOURCE=str(root.parent),
        ENTROLY_VERIFICATION_CONTRACT=str(cfg.contract),
        ENTROLY_VERIFICATION_ARTIFACT=str(cfg.artifact),
    )
    assert "Hold release" in run()["systemMessage"]
