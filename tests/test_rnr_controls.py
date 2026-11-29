import itertools
import math
import random

import pytest

from entroly.rnr import RNRAnalyzer, _null_indices


def test_null_permutation_preserves_multiset_and_changes_every_content():
    for size in range(2, 8):
        for pool in itertools.combinations_with_replacement("abc", size):
            possible = max(pool.count(value) for value in set(pool)) * 2 <= size
            if not possible:
                with pytest.raises(ValueError):
                    _null_indices(pool, random.Random(42))
                continue
            indices = _null_indices(pool, random.Random(42))
            assert sorted(indices) == list(range(size))
            assert all(pool[i] != pool[j] for i, j in enumerate(indices))


def test_impossible_control_is_rejected_before_invoking_scorer():
    calls = []
    with pytest.raises(ValueError, match="half the pool"):
        RNRAnalyzer(lambda evidence, claim: calls.append(evidence)).compute([("a", "x", 0)])
    assert calls == []


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1, True])
def test_invalid_scores_cannot_become_measurements(value):
    with pytest.raises(ValueError, match="finite number"):
        RNRAnalyzer(lambda evidence, claim: value).compute([("a", "x", 0), ("b", "y", 1)])


@pytest.mark.parametrize("count", [0, -1, 1.5, True])
def test_invalid_shuffle_count_is_rejected(count):
    with pytest.raises(ValueError, match="positive integer"):
        RNRAnalyzer(lambda evidence, claim: 0).compute([], n_shuffles=count)


def test_mi_counts_observations_before_averaging_scores():
    # Every real score is 0.5. Null scores alternate 0 and 1, so their
    # per-item mean can be 0.5 even though the distributions differ completely.
    calls = []

    def scorer(evidence, claim):
        value = 0.5 if evidence == claim else float((len(calls) // 2) % 2)
        calls.append(value)
        return value

    result = RNRAnalyzer(scorer).compute(
        [("a", "a", 0), ("b", "b", 1)], n_shuffles=4,
    )
    assert result.mutual_information == pytest.approx(math.log(2), abs=1e-6)
    assert result.necessity_fraction == 1
    assert result.n_real == 2 and result.n_null == 8


def test_claim_only_scorer_has_zero_sensitivity():
    result = RNRAnalyzer(lambda evidence, claim: float(claim)).compute(
        [("a", "0", 0), ("b", "1", 1)], n_shuffles=5,
    )
    assert result.mutual_information == 0
    assert result.necessity_fraction == 0
