"""Regression, evidence, bounded-state and no-I/O contracts for the preview."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import socket
import subprocess

import pytest

from benchmarks.closed_rsi_preview import benchmark
from entroly import closed_rsi as rsi, closed_rsi_verifier as verifier

ROW = ((0, 1, 1, 1), 1)
FIXED = (ROW[0], 0)
SLATE = [
    {"source": "file:alpha.py", "content": "pass"},
    {"source": "file:private_path.py#L4", "content": "def private_query(): pass"},
]


def test_deterministic_mechanism_benchmark(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("the learner attempted I/O")

    monkeypatch.setattr(socket, "socket", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(subprocess, "Popen", deny)
    monkeypatch.setattr("builtins.open", deny)
    monkeypatch.setattr(Path, "open", deny)
    a = benchmark()
    assert a == benchmark()
    assert not a["production_applied"] and a["extra_model_calls"] == 0
    assert (a["shadow_promotions"], a["rollbacks"]) == (2, 1)
    assert a["negative_control"]["last_decision"] == "rejected"
    assert (
        a["negative_control"]["shadow_hits"]
        == a["negative_control"]["fixed_hits"]
        == 32
    )
    assert [p["rate"] for p in a["phases"]] == [0.75, 0.25, 0.25, 0.75]
    assert [p["shadow_hits"] for p in a["phases"]] == [0, 2, 8, 0]
    assert [p["fixed_hits"] for p in a["phases"]] == [0, 0, 0, 0]


def test_proposer_does_not_train_on_exam_rows(monkeypatch):
    seen = []
    orig = rsi._fit

    def track(weights, rate, rows):
        seen.append(rows)
        return orig(weights, rate, rows)

    monkeypatch.setattr(rsi, "_fit", track)
    m = rsi.Shadow()
    for i in range(32):
        m.observe(((0, 1, 1, 1), 1) if i < 12 or 20 <= i < 24 else ((0, 2, 2, 2), 2))
    assert m.promotions == 1
    assert {len(r) for r in seen} == {4, 8}
    assert all(row == ROW for batch in seen for row in batch)


def test_independent_numeric_replay():
    start = rsi.Policy()
    rows = (ROW,) * 32
    child = rsi._fit(start.weights, 0.75, rows[20:24])[1]

    def valid(w=child, r=rows, anchors=()):
        return verifier.verify(start.weights, start.rate, 0.75, r, w, anchors)

    assert valid()
    assert not valid(r=rows[:-1])
    assert not valid(w=(float("nan"), *child[1:]))
    assert not valid(w=start.weights)
    assert not valid(anchors=(FIXED,))
    assert not valid(r=(((0, 1, 1, 10), 1),) + rows[1:])
    assert not valid(r=(((0, 1, 1, 1), True),) + rows[1:])
    for index in (12, 19, 24, 31):
        assert not valid(r=rows[:index] + (FIXED,) + rows[index + 1 :])


def test_verifier_veto(monkeypatch):
    monkeypatch.setattr(verifier, "verify", lambda *args: False)
    m = rsi.Shadow()
    for _ in range(32):
        m.observe(ROW)
    assert not m.promotions and not m.rows and m.decision == "rejected"
    assert m.policy == rsi.Policy()


def test_rollback_quarantines_rate_and_resets_incomplete_batch():
    m = rsi.Shadow()
    for _ in range(37):
        m.observe(ROW)
    assert m.policy.rate == 0.75
    m.observe(FIXED)
    assert m.policy == rsi.Policy() and m.rollbacks == 1
    assert m.quarantine == {0.75} and not m.rows
    for _ in range(32):
        m.observe(ROW)
    assert m.policy.rate != 0.75


def test_ephemeral_match_preserves_input_and_omits_raw_values():
    p = rsi.Preview()
    original = deepcopy(SLATE)
    p.prepare("private_id", "private_query", SLATE)
    assert original == SLATE
    other = rsi.Preview()
    other.prepare("private_id", "private_query", SLATE)
    assert set(other._pending).isdisjoint(p._pending)
    for value in ("private_id", "private_query", "private_path", "def private"):
        assert value not in repr(p._pending) + json.dumps(p.status())
    p.read("private_id", "private_path.py")
    p.read("private_id", "alpha.py")
    p.settle("private_id", True)
    assert p.status()["examples"] == 1 and not p.status()["fixed_hits"]
    assert other.status()["examples"] == 0
    assert not p.status()["pending"]


@pytest.mark.parametrize(
    "invalid",
    [
        [],
        SLATE[:1],
        SLATE[:1] * 2,
        [{"source": "file:../escape.py"}, SLATE[0]],
        [{"source": "file:/absolute.py"}, SLATE[0]],
        [{"source": "tool:output"}, SLATE[0]],
    ],
)
def test_no_ineligible_selection(invalid):
    p = rsi.Preview()
    p.prepare("rid", "query", invalid)
    assert not p.status()["pending"]


def test_abstentions_wrong_request_failures_no_replay():
    p = rsi.Preview()
    for key in ("a", "b", "c", "d", "e"):
        p.prepare(key, "test same", SLATE)
    p.read("unrelated", "alpha.py")
    p.settle("a", True)
    p.read("b", "alpha.py")
    p.settle("b", False)
    p.settle("b", True)
    p.read("c", "unknown.py")
    p.read("c", "alpha.py")
    p.settle("c", True)
    assert not p.status()["examples"]
    for key in ("e", "d"):
        p.read(key, "alpha.py")
        p.settle(key, True)
        p.settle(key, True)
    assert p.status()["examples"] == 1 and p.status()["skipped"] == 4


def test_policy_boundary_discards_inflight_reads():
    p = rsi.Preview()
    p.prepare("earlier", "earlier input", SLATE)
    p.read("earlier", "alpha.py")
    for i in range(32):
        key = f"r{i}"
        p.prepare(key, f"private query {i}", SLATE)
        p.read(key, "private_path.py")
        p.settle(key, True)
    assert p.status()["shadow_promotions"] == 1
    p.settle("earlier", True)
    assert p.status()["examples"] == 32
    assert p.status()["skipped"] == 1
    assert p.status()["rollbacks"] == 0


def test_bounded_expiration_and_concurrent_settlement(monkeypatch):
    monkeypatch.setattr(rsi.time, "monotonic", lambda: 1)
    p = rsi.Preview()
    for i in range(100):
        p.prepare(str(i), f"private{i}", SLATE)
    assert p.status()["pending"] == rsi.MAX_PENDING
    p.read("99", "alpha.py")
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda _: p.settle("99", True), range(32)))
    assert p.status()["examples"] == 1
    monkeypatch.setattr(rsi.time, "monotonic", lambda: rsi.TTL + 1)
    p.settle("98", True)
    assert p.status()["pending"] == 0
    assert p.status()["skipped"] == 99
