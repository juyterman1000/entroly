"""Offline mutation drill. Three synthetic reviewers, real verification, no provider calls."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from uuid import uuid4
from dataclasses import replace

from entroly.release_gate import Approval, ReleaseGate, Surface
from examples.reliability_host import contract_probe

from entroly.independent_verification import VerificationConfig, VerificationSession


def cases(seed):
    rng = Random(seed)
    money = rng.randrange(10, 5000)
    threshold = rng.randrange(5001, 50000)
    next_fee = money + rng.randrange(1, 50)
    first = {
        "schema": "shipping.v1",
        "revision": 1,
        "approved": True,
        "rules": [dict(id="R1", region="US", free_from=threshold, fee=money)],
    }
    second = deepcopy(first)
    second["revision"] = 2
    second["rules"][0]["fee"] = next_fee
    yield (
        first,
        second,
        {"US": [[0, money], [threshold, 0]]},
        {"US": [[0, next_fee], [threshold, 0]]},
        lambda a: a["US"][-1] == [threshold, 0],
    )

    action = rng.choice(["write", "export", "approve"])
    resource = "record_" + str(rng.randint(1, 10000))
    first = dict(
        schema="rbac.v1",
        revision=1,
        approved=True,
        roles=["editor"],
        resources=[resource],
        actions=["read", action],
        rules=[dict(id="R1", role="editor", resource=resource, allow=["read", action])],
    )
    second = deepcopy(first)
    second["revision"] = 2
    second["rules"][0]["allow"] = ["read"]
    yield (
        first,
        second,
        {"editor": {resource: ["read", action]}},
        {"editor": {resource: ["read"]}},
        lambda a: "read" in a["editor"][resource],
    )

    event = rng.choice(["publish", "issue", "send"])
    state = "pending_" + str(rng.randint(1, 10000))
    first = dict(
        schema="state_machine.v1",
        revision=1,
        approved=True,
        initial="draft",
        terminal=["done"],
        states=["draft", state, "done"],
        events=["submit", event],
        rules=[
            dict(
                id="R1",
                from_state="draft",
                transitions={"submit": state, event: "done"},
            ),
            dict(id="R2", from_state=state, transitions={event: "done"}),
        ],
    )
    second = deepcopy(first)
    second["revision"] = 2
    del second["rules"][0]["transitions"][event]
    old = dict(
        initial="draft",
        transitions={
            "draft": {"submit": state, event: "done"},
            state: {event: "done"},
            "done": {},
        },
    )
    new = deepcopy(old)
    del new["transitions"]["draft"][event]
    yield (
        first,
        second,
        old,
        new,
        lambda a: a["transitions"]["draft"]["submit"] == state,
    )


def trial(root, first, second, old, new, legacy):
    path = root / "artifact.json"
    source = [first]
    session = VerificationSession(
        root,
        VerificationConfig(
            None, path, read_approved=lambda: json.dumps(source[0]).encode()
        ),
    )

    def submit(artifact):
        path.write_text(json.dumps(artifact), encoding="utf-8")
        session.run("handoff")
        return session.run("verify")

    session.run("begin_task")
    original = submit(old)
    token = original.get("receipt_id", "")
    # Host-authenticated simulated roles. Only handles reach the release gate.
    owner, refactorer, reviewer = (uuid4() for _ in range(3))
    rules = frozenset(int(rule["id"][1:]) for rule in first["rules"])
    approval = Approval(
        uuid4(),
        1,
        uuid4(),
        uuid4(),
        uuid4(),
        (owner, refactorer, reviewer),
        rules,
        frozenset((n, Surface.CONTRACT) for n in rules),
    )
    live = [approval]

    def verifier(_):
        return VerificationSession(root, session.config)

    probes = {(n, Surface.CONTRACT): contract_probe(n, verifier) for n in rules}

    def start():
        gate = ReleaseGate(live[0], lambda: live[0], probes)
        ticket = gate.handoff(owner, gate.initial_ticket).ticket
        return gate, gate.handoff(refactorer, ticket).ticket

    old_gate, ticket = start()
    # An external choice alone is invisible until an authorized source changes.
    blind = session.run("signoff", token)
    source[0] = second
    live[0] = replace(approval, revision=2, contract=uuid4())
    withdrawn = old_gate.handoff(reviewer, ticket)
    stale = session.run("signoff", token)
    changes = session.run("sync_requirements")
    refusal = submit(old)
    wrong_gate, ticket = start()
    rejected = wrong_gate.handoff(reviewer, ticket)
    fixed = submit(new)
    live[0] = replace(live[0], candidate=uuid4())
    new_gate, ticket = start()
    reviewed = new_gate.handoff(reviewer, ticket)
    releases = []

    def commit(expected):
        if expected != live[0] or releases:
            return False
        releases.append(expected)
        return True

    released = new_gate.commit(reviewed.ticket, commit)
    duplicate = new_gate.commit(reviewed.ticket, commit)
    final = session.run("signoff", fixed.get("receipt_id", ""))
    return {
        "prior_route_revoked": withdrawn.decision == "stale",
        "incorrect_release_blocked": rejected.decision == "block",
        "corrected_release_once": released.decision == "committed"
        and duplicate.decision == "invalid_ticket"
        and len(releases) == 1,
        "initial_pass": original["decision"] == "accept_within_scope",
        "unreported_change_still_accepted": blind["decision"] == "accept_within_scope",
        "old_smoke_still_green": legacy(old) and legacy(new),
        "stale_signoff_refused": stale.get("reason") == "requirements_changed",
        "changed_rule_located": changes.get("changes", {}).get("changed") == ["R1"],
        "wrong_artifact_blocked": refusal["decision"] == "block",
        "corrected_artifact_accepted": final["decision"] == "accept_within_scope",
    }


def run(start, rounds):
    if not 1 <= rounds <= 10000:
        raise ValueError("choose 1 to 10000 rounds")
    counts = {}
    failures = []
    with TemporaryDirectory() as directory:
        for seed in range(start, start + rounds):
            for case in cases(seed):
                domain = case[0]["schema"]
                result = trial(Path(directory), *case)
                counts.setdefault(domain, Counter()).update(result)
                if not all(result.values()):
                    failures.append(
                        {"seed": seed, "domain": domain, "observations": result}
                    )
    return {
        "first_seed": start,
        "rounds_per_domain": rounds,
        "observations": counts,
        "unexpected": failures,
        "limits": "Repeated synthetic rule changes, deliberately partial smoke checks, no live agents or competitive ranking.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--rounds", type=int, default=100)
    args = parser.parse_args()
    result = run(args.seed, args.rounds)
    print(json.dumps(result, sort_keys=True, indent=2))
    raise SystemExit(int(bool(result["unexpected"])))
