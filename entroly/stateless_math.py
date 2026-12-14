"""Content-free finite optimization primitives.

Only bounded integers, booleans, None and tuples of those values enter this
module. Ordinals refer to positions in caller-owned arrays, not identities.
No I/O, network, logging, hashing, callbacks, global cache or owned history.
The caller computes features, retains originals and applies decisions.
"""
from __future__ import annotations

from dataclasses import dataclass

MAX_SCENARIOS = 64
MAX_ACTIONS = 64
MAX_CANDIDATES = 64
MAX_BUDGET = 65_536
MAX_VALUE = 2**31 - 1


def _integer(value: int, maximum: int = MAX_VALUE) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError("expected bounded nonnegative integer")
    return value


def _signal(value: bool | None) -> None:
    if value is not None and type(value) is not bool:
        raise ValueError("expected bool or None")


def _tuple(value: tuple, maximum: int, *, nonempty: bool = True) -> None:
    if type(value) is not tuple or len(value) > maximum or (nonempty and not value):
        raise ValueError("expected bounded tuple")


@dataclass(frozen=True, slots=True)
class DecisionCertificate:
    action: int
    worst_regret: int
    worst_regrets: tuple[int, ...]
    common_optima: tuple[int, ...]


def certify_decision(losses: tuple[tuple[int, ...], ...]) -> DecisionCertificate:
    """Exact finite minimax regret on caller-supplied loss scenarios.

    A zero-regret action is optimal in every supplied scenario, including ties.
    This certifies decision equivalence over those scenarios, not recovery of
    missing history or validity/completeness of the scenario set.
    All losses must share a caller-defined integer unit.
    """
    _tuple(losses, MAX_SCENARIOS)
    _tuple(losses[0], MAX_ACTIONS)
    n = len(losses[0])
    worst = [0] * n
    for row in losses:
        _tuple(row, MAX_ACTIONS)
        if len(row) != n:
            raise ValueError("loss matrix must be rectangular")
        for loss in row:
            _integer(loss)
        best = min(row)
        for j, loss in enumerate(row):
            worst[j] = max(worst[j], loss - best)
    action = min(range(n), key=lambda j: (worst[j], j))
    return DecisionCertificate(
        action, worst[action], tuple(worst),
        tuple(j for j in range(n) if worst[j] == 0),
    )


@dataclass(frozen=True, slots=True)
class BudgetPlan:
    feasible: bool
    selected: tuple[int, ...]
    tokens: int
    value: int
    required_tokens: int


def plan_budget(
    costs: tuple[int, ...],
    values: tuple[int, ...],
    mandatory: tuple[bool, ...],
    budget: int,
) -> BudgetPlan:
    """Exact additive 0/1 selection with required evidence and a hard budget.

    Feasibility is never manufactured by dropping mandatory evidence. When
    required evidence alone exceeds budget the host must expand, split or
    abstain. Ties prefer lower token use, then lower ordinal bitmask.
    Complexity O(n*budget) time, O(budget) state; intentionally bounded.
    """
    _tuple(costs, MAX_CANDIDATES, nonempty=False)
    _tuple(values, MAX_CANDIDATES, nonempty=False)
    _tuple(mandatory, MAX_CANDIDATES, nonempty=False)
    budget = _integer(budget, MAX_BUDGET)
    if not len(costs) == len(values) == len(mandatory):
        raise ValueError("candidate vectors must have equal lengths")
    for cost, value, needed in zip(costs, values, mandatory):
        _integer(cost, MAX_BUDGET)
        _integer(value)
        if type(needed) is not bool:
            raise ValueError("mandatory flags must be bool")
    required = sum(c for c, needed in zip(costs, mandatory) if needed)
    if required > budget:
        return BudgetPlan(False, (), 0, 0, required)
    fixed_value = sum(v for v, needed in zip(values, mandatory) if needed)
    fixed_mask = sum(1 << i for i, needed in enumerate(mandatory) if needed)
    # Only reachable exact weights are represented. A snapshot makes the
    # zero-cost case 0/1 as well, rather than allowing repeat use.
    dp = {0: (0, 0)}
    capacity = budget - required
    for i, (cost, value, needed) in enumerate(zip(costs, values, mandatory)):
        if needed or cost > capacity:
            continue
        for weight, (score, mask) in tuple(dp.items()):
            new_weight = weight + cost
            if new_weight > capacity:
                continue
            candidate = (score + value, mask | (1 << i))
            old = dp.get(new_weight)
            if old is None or (candidate[0], -candidate[1]) > (old[0], -old[1]):
                dp[new_weight] = candidate
    weight, (score, mask) = max(
        dp.items(), key=lambda item: (item[1][0], -item[0], -item[1][1])
    )
    selected_mask = mask | fixed_mask
    return BudgetPlan(
        True, tuple(i for i in range(len(costs)) if selected_mask & (1 << i)),
        required + weight, fixed_value + score, required,
    )


@dataclass(frozen=True, slots=True)
class HygieneDecision:
    near_duplicate: bool | None
    stale: bool | None
    missing_source: bool | None
    contradiction: bool | None


def assess_hygiene(
    intersection: int,
    union: int,
    *,
    source_present: bool | None,
    current: bool | None,
    contradictory: bool | None,
    threshold_numerator: int = 4,
    threshold_denominator: int = 5,
) -> HygieneDecision:
    """Classify caller-computed set overlap and verified three-state signals.

    The Jaccard threshold is compared exactly with integer arithmetic.
    An empty union is unknown. No content, paths or identifiers are accepted.
    A duplicate flag is advisory; it never authorizes deletion.
    """
    _integer(intersection)
    _integer(union)
    _integer(threshold_numerator)
    _integer(threshold_denominator)
    if intersection > union or not 0 < threshold_denominator or threshold_numerator > threshold_denominator:
        raise ValueError("invalid set counts or threshold")
    for signal in (source_present, current, contradictory):
        _signal(signal)
    near = None if not union else intersection * threshold_denominator >= union * threshold_numerator
    return HygieneDecision(
        near,
        None if current is None else not current,
        None if source_present is None else not source_present,
        contradictory,
    )


def permit_cache_reuse(
    *,
    same_source: bool | None,
    same_contract: bool | None,
    same_output: bool | None,
    same_scope: bool | None,
    prior_delivery_available: bool | None,
    fresh_requested: bool | None,
) -> bool:
    """Fail-closed mathematical cache predicate; host verifies every signal.

    Does not compute or retain identifiers/fingerprints. A fresh request or
    unknown verification never authorizes reuse.
    """
    evidence = (same_source, same_contract, same_output, same_scope, prior_delivery_available)
    for signal in (*evidence, fresh_requested):
        _signal(signal)
    return fresh_requested is False and all(signal is True for signal in evidence)
