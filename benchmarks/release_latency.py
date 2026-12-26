"""Offline stage timings of review and simulated commit on one local shipping policy.

100 alternating paired trials per size after six warm-ups. Includes a changed
artifact control during warm-up. No provider requests or deployment. Stage
times are nested and their percentiles must not be added together.
"""

from time import perf_counter_ns as now
from statistics import median
from tempfile import TemporaryDirectory
from pathlib import Path
from uuid import uuid4
from collections import Counter, defaultdict
import json
from entroly.release_gate import Approval, ReleaseGate, Surface
from entroly.independent_verification import VerificationConfig, VerificationSession
from examples.reliability_host import contract_probe, contract_batch


def stats(x):
    return round(median(x) / 1e6, 3), round(sorted(x)[94] / 1e6, 3)


def compare(root, n):
    rules = [
        dict(id=f"R{i}", region="A" + chr(64 + i), free_from=5000, fee=400 + i)
        for i in range(1, n + 1)
    ]
    contract = dict(schema="shipping.v1", revision=1, approved=True, rules=rules)
    artifact = {r["region"]: [[0, r["fee"]], [5000, 0]] for r in rules}
    cfg = VerificationConfig(root.parent / "c.json", Path("a.json"))
    cfg.contract.write_text(json.dumps(contract))
    path = root / "a.json"
    path.write_text(json.dumps(artifact))
    ids = frozenset(range(1, n + 1))
    actor = uuid4()
    approval = Approval(
        uuid4(),
        1,
        uuid4(),
        uuid4(),
        uuid4(),
        (actor,),
        ids,
        frozenset((i, Surface.CONTRACT) for i in ids),
    )

    class Session(VerificationSession):
        def run(self, action):
            start = now()
            result = super().run(action)
            costs[action] += now() - start
            return result

    def new(a):
        start = now()
        result = Session(root, cfg)
        costs["session"] += now() - start
        costs["count"] += 1
        return result

    def trial(batch, tamper=False):
        if batch:
            gate = ReleaseGate(
                approval, lambda: approval, {}, contract_batch=contract_batch(new)
            )
        else:
            probes = {key: contract_probe(key[0], new) for key in approval.checks}
            gate = ReleaseGate(approval, lambda: approval, probes)
        before = now()
        r = gate.handoff(actor, gate.initial_ticket)
        assert r.decision == "reviewed", r
        after_review = now()
        if tamper:
            faulty = dict(artifact)
            faulty[next(reversed(artifact))] = [[0, 999], [5000, 0]]
            path.write_text(json.dumps(faulty))
        r = gate.commit(r.ticket, lambda a: a == approval)
        end = now()
        assert r.decision == ("block" if tamper else "committed"), r
        if tamper:
            path.write_text(json.dumps(artifact))
        assert costs["count"] == (2 if batch else 2 * n)
        costs["total"] = end - before
        costs["review"] = after_review - before
        costs["commit"] = end - after_review

    values = [defaultdict(list), defaultdict(list)]
    for i in range(-6, 100):
        for b in (i % 2, 1 - i % 2):
            costs = Counter()
            trial(b, i == -6)
            if i >= 0:
                for k, v in costs.items():
                    values[b][k].append(v)
    for b, m in enumerate(values):
        print(
            json.dumps(
                dict(
                    rules=n,
                    batched=bool(b),
                    full_passes=m["count"][0],
                    median_p95_ms={k: stats(v) for k, v in m.items() if k != "count"},
                )
            )
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Please run with assertions enabled")
    with TemporaryDirectory() as d:
        root = Path(d) / "root"
        root.mkdir()
        for n in (1, 4, 16):
            compare(root, n)
