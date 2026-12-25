"""Targeted production-hardening tests for the v1.0.94 release."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import entroly.evidence_tracer as evidence_tracer
from entroly.execution_retrieval import (
    ExecutionTopology,
    extract_execution_frames,
    parse_tracer_execution,
)
from entroly.handoff_acceptance_gate import HandoffAcceptanceGate
from entroly.handoff_authority import (
    AuthorityRefused,
    accept_handoff,
    build_offer,
    generate_host_key,
    issue_assertion,
    load_trust,
    offer_digest,
)
from entroly.work_graph_cli import build_parser
from entroly.work_graph_path_policy import (
    apply_policy,
    load_or_create_path_secret,
    sensitive_id,
)


def _ok_verifier(req: dict) -> dict:
    return {
        "challenge": req["challenge"],
        "candidate_sha256": req["candidate_sha256"],
        "checks": {name: True for name in req["checks"]},
    }


def _seed_inbox_offer(
    tmp_path: Path,
    *,
    from_agent: str,
    to_agent: str,
    workspace_commitment: str,
) -> tuple[Path, str, str, str, dict]:
    from entroly.work_graph_store import WorkGraphStore

    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True, capture_output=True)
    (repo / "app.py").write_text("print('v1')\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "base"], check=True, capture_output=True)

    store = WorkGraphStore.for_repository(repo, root=tmp_path / "state")
    store.claim_work(repo, agent_id=from_agent, task_title="Hardening check")
    workstream = str(store.load().unfinished()[0]["node_id"])
    receipt = store.handoff(workstream, from_agent, to_agent)
    offer = build_offer(
        handoff_receipt=receipt,
        workstream=workstream,
        from_agent=from_agent,
        to_agent=to_agent,
        repo_id=store.repo_id,
        base_epoch=0,
        workspace_commitment=workspace_commitment,
    )
    import hashlib

    key = hashlib.sha256(str(receipt["payload_commitment"]).encode("utf-8")).hexdigest()
    inbox_dir = store.repo_dir / "handoffs"
    inbox_dir.mkdir(parents=True, exist_ok=True)
    (inbox_dir / f"{key}.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "handoff": receipt,
                "offer": offer,
            }
        ),
        encoding="utf-8",
    )
    return store.repo_dir, store.repo_id, workstream, f"handoff:{key}", offer


def _write_trust(tmp_path: Path, pub_hex: str) -> Path:
    trust_path = tmp_path / "trust.json"
    trust_path.write_text(
        json.dumps(
            {
                "schema": "entroly.handoff-trust.v1",
                "audience": "entroly-work",
                "issuers": {"host-a": [pub_hex]},
            }
        ),
        encoding="utf-8",
    )
    return trust_path


def test_handoff_acceptance_gate_enforces_challenge_mutation_and_capabilities() -> None:
    files = {"app.py": "def run():\n    return 1\n"}
    gate = HandoffAcceptanceGate(
        checks=("unit", "lint"),
        verifier=_ok_verifier,
        verifier_id="oracle-v1",
        required_capabilities=("python",),
    )

    ok = gate.verify(files, capabilities=("python", "git"))
    assert ok.accepted is True
    assert ok.reason == "verified"
    assert gate.is_current(ok, files) is True
    assert gate.is_current(ok, {"app.py": "def run():\n    return 2\n"}) is False

    cap_fail = gate.verify(files, capabilities=("git",))
    assert cap_fail.accepted is False
    assert cap_fail.reason == "successor_capability_mismatch"

    forged_gate = HandoffAcceptanceGate(
        checks=("unit",),
        verifier=lambda req: {
            "challenge": "wrong-nonce",
            "candidate_sha256": req["candidate_sha256"],
            "checks": {"unit": True},
        },
        verifier_id="oracle-v1",
    )
    assert forged_gate.verify(files).reason == "unverifiable_host_evidence"

    def mutating_verifier(req: dict) -> dict:
        req["files"]["app.py"] = "tampered"
        return _ok_verifier(req)

    mut_gate = HandoffAcceptanceGate(
        checks=("unit",),
        verifier=mutating_verifier,
        verifier_id="oracle-v1",
    )
    assert mut_gate.verify(files).reason == "verifier_mutated_inputs"


def test_accept_handoff_enforces_acceptance_gate_and_matching_workspace(
    tmp_path: Path,
) -> None:
    pytest.importorskip("cryptography")
    from entroly.work_graph import WorkGraph, WorkGraphUnavailableError

    try:
        WorkGraph("native-probe")
    except WorkGraphUnavailableError as exc:
        pytest.skip(str(exc))

    priv_hex, pub_hex = generate_host_key()
    trust = load_trust(str(_write_trust(tmp_path, pub_hex)))
    ws_commit = "sha256:" + ("a" * 64)

    state_dir, repo_id, workstream, handoff_ref, offer = _seed_inbox_offer(
        tmp_path,
        from_agent="claude",
        to_agent="codex",
        workspace_commitment=ws_commit,
    )
    assertion = issue_assertion(
        priv_hex,
        issuer="host-a",
        audience="entroly-work",
        subject="codex",
        workspace=repo_id,
        task=workstream,
        handoff=offer_digest(offer),
    )

    # 1. Stale workspace commitment refused when require_matching_workspace=True
    with pytest.raises(AuthorityRefused) as stale_exc:
        accept_handoff(
            state_dir,
            repo_id=repo_id,
            handoff_ref=handoff_ref,
            assertion=assertion,
            trust=trust,
            workspace_commitment="sha256:" + ("b" * 64),
            require_matching_workspace=True,
        )
    assert stale_exc.value.code == "stale-workspace"

    # 2. Gate configured without candidate_files refuses fail-closed
    gate = HandoffAcceptanceGate(
        checks=("unit",),
        verifier=_ok_verifier,
        verifier_id="oracle-v1",
        required_capabilities=("python",),
    )
    with pytest.raises(AuthorityRefused) as missing_files_exc:
        accept_handoff(
            state_dir,
            repo_id=repo_id,
            handoff_ref=handoff_ref,
            assertion=assertion,
            trust=trust,
            workspace_commitment=ws_commit,
            require_matching_workspace=True,
            acceptance_gate=gate,
        )
    assert missing_files_exc.value.code == "acceptance-check-failed"

    # 3. Missing successor capability refuses with capability-mismatch
    with pytest.raises(AuthorityRefused) as cap_exc:
        accept_handoff(
            state_dir,
            repo_id=repo_id,
            handoff_ref=handoff_ref,
            assertion=assertion,
            trust=trust,
            workspace_commitment=ws_commit,
            require_matching_workspace=True,
            acceptance_gate=gate,
            candidate_files={"app.py": "ok\n"},
            successor_capabilities=(),
        )
    assert cap_exc.value.code == "capability-mismatch"

    # 4. Valid candidate + capability + matching workspace advances epoch 1
    accepted = accept_handoff(
        state_dir,
        repo_id=repo_id,
        handoff_ref=handoff_ref,
        assertion=assertion,
        trust=trust,
        workspace_commitment=ws_commit,
        require_matching_workspace=True,
        acceptance_gate=gate,
        candidate_files={"app.py": "ok\n"},
        successor_capabilities=("python",),
    )
    assert accepted["outcome"] == "accepted"
    assert accepted["epoch"]["epoch"] == 1
    assert accepted["acceptance"]["accepted"] is True
    assert accepted["acceptance"]["contract_sha256"] == gate.contract_sha256


def test_work_graph_cli_accept_exposes_require_matching_workspace_flag() -> None:
    parser = build_parser()
    parsed = parser.parse_args(
        [
            "accept",
            "--handoff-ref",
            "handoff:" + ("0" * 64),
            "--assertion",
            "assertion.json",
            "--require-matching-workspace",
        ]
    )
    assert parsed.require_matching_workspace is True


def test_keyed_path_policy_defeats_unkeyed_filename_lookup(tmp_path: Path) -> None:
    secret_a = load_or_create_path_secret(tmp_path / "repo_a")
    secret_a_again = load_or_create_path_secret(tmp_path / "repo_a")
    secret_b = load_or_create_path_secret(tmp_path / "repo_b")
    assert len(secret_a) == 32
    assert secret_a == secret_a_again
    assert secret_a != secret_b

    unkeyed = sensitive_id(".env")
    keyed_a = sensitive_id(".env", secret=secret_a)
    keyed_b = sensitive_id(".env", secret=secret_b)
    assert keyed_a != unkeyed
    assert keyed_a != keyed_b

    res = apply_policy(["src/app.py", ".env", "node_modules/pkg/index.js"], secret=secret_a)
    assert res.paths == ["src/app.py"]
    assert res.sensitive_ids == [keyed_a]
    assert res.generated_omitted == 1


def test_execution_retrieval_and_dynamic_import_tracer(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "worker.py").write_text(
        "def compute(x):\n    return x * 2\n", encoding="utf-8"
    )
    (repo / "pkg" / "entry.py").write_text(
        "import importlib\n"
        "def run():\n"
        "    mod = importlib.import_module('pkg.worker')\n"
        "    return mod.compute(21)\n"
        "if __name__ == '__main__':\n"
        "    assert run() == 42\n",
        encoding="utf-8",
    )
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")

    # Tier 2 traceback parser keeps ordinary in-repo frames and drops sensitive/traversal paths
    tb = (
        'Traceback (most recent call last):\n'
        f'  File "{repo / "pkg" / "entry.py"}", line 4, in run\n'
        f'  File "{repo / ".env"}", line 1, in leak\n'
        '  File "../outside.py", line 9, in escape\n'
        f'  File "{repo / "pkg" / "worker.py"}", line 2, in compute\n'
    )
    frames = extract_execution_frames(repo, tb)
    assert [f.path for f in frames] == ["pkg/worker.py", "pkg/entry.py"]
    assert frames[0].weight > frames[1].weight

    # Tier 1 live tracer captures dynamic importlib.import_module edge
    trace_dir = tmp_path / "traces"
    trace_dir.mkdir(parents=True)
    site_dir = tmp_path / "site_hook"
    site_dir.mkdir(parents=True)
    (site_dir / "sitecustomize.py").write_text(
        Path(evidence_tracer.__file__).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(site_dir), str(repo)])
    env[evidence_tracer.TRACE_DIR_ENV] = str(trace_dir)
    proc = subprocess.run(
        [sys.executable, str(repo / "pkg" / "entry.py")],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = parse_tracer_execution(repo, trace_dir)
    assert ("pkg/entry.py", "pkg/worker.py") in parsed["runtime_edges"]

    topo = ExecutionTopology(repo, tmp_path / "topo")
    committed = topo.record_attested_trace(parsed, passed=True, scope_id="req-1")
    assert committed["recorded_nodes"] >= 2
    assert committed["recorded_edges"] >= 1
    scores = topo.score_candidates(
        ["pkg/entry.py"], ["pkg/worker.py", "pkg/entry.py"], scope_id="req-1"
    )
    assert scores["pkg/worker.py"] > 0.0
