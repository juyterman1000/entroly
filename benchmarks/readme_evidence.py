"""Run synthetic permission checks and recount the archived README evaluations offline."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from entroly.independent_verification import VerificationConfig, VerificationSession

RESULTS = Path(__file__).resolve().parent / "results"
OUTPUT = RESULTS / "readme_evidence.json"
SUITES = ("needle", "longbench", "bfcl", "squad", "gsm8k", "mmlu", "truthfulqa")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def scores(folder=RESULTS):
    """Validate the counts against the seven existing summaries. No model calls."""
    suites = {}
    for name in SUITES:
        summary = folder / f"{name}_accuracy.json"
        audit = folder / f"{name}_audit.jsonl"
        (record,) = json.loads(summary.read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines()]
        n = len(rows)
        meta = record["provenance"]
        require(record["benchmark"] == name and meta["model"] == "gpt-4o-mini", name)
        require(n == record["samples"] == meta["audit_record_count"] and n > 0, name)
        require(meta["audit_jsonl"] == audit.name, name)
        require([r["index"] for r in rows] == list(range(n)), name)
        stats = {
            "n": n, "budget": meta["budget"], "source_revision": meta["git_sha"],
            "input_sha256": {p.name: digest(p) for p in (summary, audit)},
        }
        for arm in ("baseline", "entroly"):
            grades = [r[f"{arm}_correct"] for r in rows]
            tokens = [r[f"{arm}_total_tokens"] for r in rows]
            require(all(type(g) is bool for g in grades), name)
            require(all(type(t) is int and t > 0 for t in tokens), name)
            require(sum(grades) / n == record[f"{arm}_accuracy"], name)
            require(round(sum(tokens) / n, 1) == record[f"{arm}_avg_tokens"], name)
            stats[arm] = {"correct": sum(grades), "tokens": sum(tokens)}
        reduction = 100 * (1 - stats["entroly"]["tokens"] / stats["baseline"]["tokens"])
        require(round(reduction, 1) == record["token_savings_pct"], name)
        stats["token_reduction_pct"] = round(reduction, 1)
        suites[name] = stats
    return suites


def verify(session):
    for step in ("begin_task", "handoff"):
        require(session.run(step)["decision"] == "pending", step)
    return session.run("verify")


def replay(root):
    """One wrong delete grant per case. Both sessions check identical bytes."""
    project = root / "project"
    project.mkdir()
    approved, artifact = root / "approved.json", project / "permissions.json"
    roles = [f"role_{i}" for i in range(8)]
    resources = ["orders", "invoices", "payments", "reports"]
    role_resources = [(role, resource) for role in roles for resource in resources]
    actions = ["read", "write", "delete"]
    rules = [
        {"id": f"R{rule_id}", "role": role, "resource": resource, "allow": actions[:2]}
        for rule_id, (role, resource) in enumerate(role_resources, start=1)
    ]
    contract = {
        "schema": "rbac.v1", "approved": True, "revision": 1,
        "roles": roles, "resources": resources, "actions": actions, "rules": rules,
    }
    approved.write_text(json.dumps(contract), encoding="utf-8")
    sessions = [
        VerificationSession(project, VerificationConfig(approved, artifact, mode=m))
        for m in ("observe", "adaptive")
    ]
    cases = []

    def compare(stage, pair=None):
        table = {r: {s: actions[:2] for s in resources} for r in roles}
        if pair:
            role, resource = pair
            table[role][resource] = ["write"] if stage == "reversal" else actions
        artifact.write_text(json.dumps(table), encoding="utf-8")
        a, b = [verify(session) for session in sessions]
        expected = "block" if pair else "accept_within_scope"
        require(a["artifact_sha256"] == b["artifact_sha256"], stage)
        require(a["decision"] == b["decision"] == expected, stage)
        require(a["checks"] == b["checks"] == len(role_resources) * len(actions), stage)
        require(a["learning"]["extra_model_calls"] == b["learning"]["extra_model_calls"] == 0, stage)
        cases.append({
            "stage": stage, "pair": list(pair) if pair else None, "decision": expected,
            "fixed_first": a["first_failure_probe"], "adaptive_first": b["first_failure_probe"],
            "adaptive_first_family": b["probe_order"][0],
        })
        return b["learning"]

    # Every role contributes one case to screening, one to validation and two
    # new cases to the comparison. Balance early and late positions.
    compare("valid")
    for role in roles:
        compare("screen", (role, resources[1]))
    for role in roles:
        status = compare("validation", (role, resources[2]))
    require(status["last"] == "promoted", "candidate promotion")
    for role in roles:
        for resource in (resources[0], resources[3]):
            compare("served", (role, resource))
    shifted = compare("reversal", role_resources[0])
    require(shifted["rollbacks"] == 1 and shifted["order"][0] == "grants", "rollback")
    compare("valid")
    served = [c for c in cases if c["stage"] == "served"]
    return {
        "fixture": "rbac.v1, 8 roles x 4 resources x 3 actions, read and write allowed",
        "checks_per_artifact_per_mode": len(role_resources) * len(actions),
        "blocked_per_mode": sum(c["decision"] == "block" for c in cases),
        "accepted_per_mode": sum(c["decision"] == "accept_within_scope" for c in cases),
        "promotion": status["comparison"],
        "served_cases": len(served),
        "median_first_failure_fixed": median(c["fixed_first"] for c in served),
        "median_first_failure_adaptive": median(c["adaptive_first"] for c in served),
        "earlier": sum(c["adaptive_first"] < c["fixed_first"] for c in served),
        "rollbacks": shifted["rollbacks"],
        "extra_model_calls": shifted["extra_model_calls"],
        "cases": cases,
    }


def generate():
    with TemporaryDirectory() as tmp:
        run = replay(Path(tmp))
    archive = scores()
    return {
        "benchmark_module": "benchmarks/readme_evidence.py",
        "harness_sha256": digest(Path(__file__)),
        "implementation": {"commit": "6656fcabd41a0c9e882eae120ebdf8142b1de2b1"},
        "reproduction_command": "python -m benchmarks.readme_evidence --check benchmarks/results/readme_evidence.json",
        "headline_eligible": False,
        "sample_size": {"served_pairs": run["served_cases"], "archived_pairs": sum(s["n"] for s in archive.values())},
        "claim_scope": "Synthetic permission-check order and a separate replay of saved gpt-4o-mini grades and total tokens.",
        "limitations": [
            "First failure is a one-based position in a complete scan, not latency or checks skipped.",
            "The permission cases deliberately repeat one defect family, then switch to a missing grant.",
            "The archive replay checks saved grades and counts. It does not rerun the model or certify the original harness.",
            "The seven workloads use different budgets. Total tokens include input and output.",
        ],
        "verification": run,
        "archived_scores": archive,
    }


def main():
    args = sys.argv[1:]
    if len(args) != 2 or args[0] not in ("--check", "--write") or Path(args[1]).resolve() != OUTPUT:
        raise SystemExit("Use --check or --write followed by benchmarks/results/readme_evidence.json")
    content = json.dumps(generate(), indent=2, sort_keys=True) + "\n"
    sidecar = OUTPUT.with_suffix(".json.sha256")
    checksum = hashlib.sha256(content.encode()).hexdigest() + "  " + OUTPUT.name + "\n"
    if args[0] == "--write":
        OUTPUT.write_text(content, encoding="utf-8", newline="\n")
        sidecar.write_text(checksum, encoding="ascii", newline="\n")
    else:
        require(OUTPUT.read_text(encoding="utf-8") == content, "Result differs from the replay")
        require(sidecar.read_text(encoding="ascii") == checksum, "Checksum mismatch")
        print("Verified the permission checks and all seven archived score tables.")


if __name__ == "__main__":
    main()
