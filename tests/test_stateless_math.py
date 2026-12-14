"""Synthetic-only tests for the content-free mathematical boundary."""
import itertools
import random

import pytest

from entroly.stateless_math import (
    assess_hygiene, certify_decision, permit_cache_reuse, plan_budget,
)


def test_decision_equivalence_with_distinct_historical_scenarios():
    result = certify_decision(((0, 4, 0), (1, 8, 1), (2, 5, 9)))
    assert result.common_optima == (0,)
    assert result.action == result.worst_regret == 0


def test_ambiguous_scenarios_are_not_claimed_recovered():
    result = certify_decision(((0, 3, 7), (9, 3, 0)))
    assert result.common_optima == ()
    assert result.worst_regrets == (9, 3, 7)
    assert (result.action, result.worst_regret) == (1, 3)


def test_minimax_matches_exhaustive_reference():
    rng = random.Random(2026)
    for _ in range(100):
        losses = tuple(tuple(rng.randrange(20) for _ in range(5)) for _ in range(7))
        regret = tuple(max(row[j] - min(row) for row in losses) for j in range(5))
        decision = certify_decision(losses)
        assert decision.worst_regrets == regret
        assert decision.action == min(range(5), key=lambda j: (regret[j], j))


def test_budget_plan_matches_exhaustive_reference():
    rng = random.Random(6)
    for _ in range(80):
        costs = tuple(rng.randrange(7) for _ in range(8))
        values = tuple(rng.randrange(10) for _ in costs)
        required = tuple(rng.randrange(5) == 0 for _ in costs)
        budget = rng.randrange(18)
        result = plan_budget(costs, values, required, budget)
        choices = []
        for flags in itertools.product((False, True), repeat=len(costs)):
            if any(need and not flag for need, flag in zip(required, flags)):
                continue
            weight = sum(c for c, flag in zip(costs, flags) if flag)
            if weight <= budget:
                value = sum(v for v, flag in zip(values, flags) if flag)
                mask = sum(1 << i for i, flag in enumerate(flags) if flag)
                choices.append((value, -weight, -mask))
        if not choices:
            assert not result.feasible and result.selected == ()
        else:
            score, neg_weight, neg_mask = max(choices)
            assert result.feasible
            assert (result.value, result.tokens) == (score, -neg_weight)
            assert sum(1 << i for i in result.selected) == -neg_mask


def test_required_evidence_cannot_be_silently_dropped():
    result = plan_budget((11, 1), (1, 100), (True, False), 10)
    assert not result.feasible and result.required_tokens == 11


def test_exact_jaccard_and_unknowns():
    result = assess_hygiene(4, 5, source_present=None, current=False, contradictory=None)
    assert result.near_duplicate is True and result.stale is True
    assert result.missing_source is None and result.contradiction is None
    assert assess_hygiene(0, 0, source_present=True, current=True, contradictory=False).near_duplicate is None


def test_cache_truth_table():
    for signals in itertools.product((True, False, None), repeat=6):
        actual = permit_cache_reuse(**dict(zip((
            "same_source", "same_contract", "same_output", "same_scope",
            "prior_delivery_available", "fresh_requested",
        ), signals)))
        assert actual == (signals == (True, True, True, True, True, False))


@pytest.mark.parametrize("bad", ["raw", 1.5, True, -1, 2**40])
def test_reject_non_numeric_or_out_of_range_loss(bad):
    with pytest.raises(ValueError):
        certify_decision(((bad,),))


def test_no_io_no_callbacks(monkeypatch):
    import builtins
    import socket
    from pathlib import Path

    def deny(*args, **kwargs):
        pytest.fail("unexpected I/O")

    with monkeypatch.context() as mp:
        mp.setattr(builtins, "open", deny)
        mp.setattr(socket, "socket", deny)
        mp.setattr(Path, "open", deny)
        mp.setattr(Path, "write_text", deny)
        assert certify_decision(((1, 0),)).action == 1
        assert plan_budget((2,), (3,), (True,), 2).selected == (0,)
        assert assess_hygiene(1, 1, source_present=True, current=None, contradictory=None).near_duplicate
