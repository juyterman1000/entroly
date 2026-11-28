import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "competitive_gate", Path(__file__).resolve().parents[1] / "benchmarks" / "competitive_gate.py"
)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def rows():
    return [
        dict(task="a", arm="native", success=True, activated=True,
             input_tokens=100, output_tokens=20, cost_usd=1, latency_ms=100),
        dict(task="a", arm="entroly", success=True, activated=True,
             input_tokens=60, output_tokens=20, cost_usd=.7, latency_ms=90),
    ]


def test_pass():
    assert gate.evaluate(rows(), "entroly", "native", 1)["screening_gate_passed"]


@pytest.mark.parametrize("key,value", [
    ("success", False), ("activated", False), ("cost_usd", 1),
    ("input_tokens", 100),
])
def test_regression(key, value):
    data = rows()
    data[1][key] = value
    assert not gate.evaluate(data, "entroly", "native", 1)["screening_gate_passed"]


@pytest.mark.parametrize("data", [rows()[:1], rows() + rows(), []])
def test_incomplete_or_duplicate(data):
    with pytest.raises(ValueError):
        gate.evaluate(data, "entroly", "native", 1)


def test_invalid_metric():
    data = rows()
    data[1]["cost_usd"] = float("nan")
    with pytest.raises(ValueError):
        gate.evaluate(data, "entroly", "native", 1)


def pair(task, *, base_cost, cand_cost, base_tokens=100, cand_tokens=60,
         base_latency=100, cand_latency=90, base_success=True, cand_success=True):
    return [
        dict(task=task, arm="native", success=base_success, activated=True,
             input_tokens=base_tokens, output_tokens=20,
             cost_usd=base_cost, latency_ms=base_latency),
        dict(task=task, arm="entroly", success=cand_success, activated=True,
             input_tokens=cand_tokens, output_tokens=20,
             cost_usd=cand_cost, latency_ms=cand_latency),
    ]


def test_one_expensive_task_cannot_carry_the_gate():
    """The defect this gate was fixed for.

    Nine tasks where the candidate is slightly *worse*, plus one very expensive
    task where it is much better. A ratio of totals reads that as an 89% cost
    reduction and passes. Per task the median is negative and only one task in
    ten improved, so the paired view refuses it.

    The assertion on `aggregate_cost_reduction` is deliberate: it pins that the
    unpaired number really would have passed, so this stays a regression test
    for the reasoning and not just for the output.
    """
    data = []
    for i in range(9):
        data += pair(f"small{i}", base_cost=1, cand_cost=1.05)
    data += pair("huge", base_cost=1000, cand_cost=100)

    report = gate.evaluate(data, "entroly", "native", 1)
    assert report["aggregate_cost_reduction"] > gate.MIN_COST_REDUCTION
    assert report["median_cost_reduction"] < 0
    assert report["tasks_with_cost_improvement"] == pytest.approx(.1)
    assert not report["screening_gate_passed"]


def test_half_the_suite_cannot_blow_up_behind_a_healthy_median():
    """The mirror of the test above, and the reason both views are gated.

    Sixteen tasks 25% cheaper, fourteen costing ten times more. The paired view
    is content -- median +0.25, 53% of tasks improved -- while the suite bills
    5.1x the baseline in total. Gating only the paired statistics passed this.

    Asserting on the paired numbers as well as the verdict keeps this a
    regression test for the reasoning: if someone drops the aggregate check,
    these three lines still describe a candidate that looks fine per task.
    """
    data = []
    for i in range(16):
        data += pair(f"win{i}", base_cost=1, cand_cost=.75)
    for i in range(14):
        data += pair(f"blowup{i}", base_cost=1, cand_cost=10)

    report = gate.evaluate(data, "entroly", "native", 30)
    assert report["median_cost_reduction"] >= gate.MIN_COST_REDUCTION
    assert report["tasks_with_cost_improvement"] >= gate.MIN_TASKS_IMPROVED
    assert report["aggregate_cost_reduction"] < 0
    assert not report["screening_gate_passed"]


def test_one_catastrophic_task_is_bounded_even_in_a_large_suite():
    # Both summaries absorb a lone outlier once the suite is big enough. At 300
    # tasks 30% cheaper, a single task costing 25x leaves the median untouched
    # and still clears the aggregate threshold (0.219 >= 0.20); only the
    # worst-case bound refuses it. The headroom is narrow -- 31x would fail the
    # aggregate too -- which is why the bound is worth having rather than
    # relying on the total to notice.
    data = []
    for i in range(300):
        data += pair(f"t{i}", base_cost=1, cand_cost=.7)
    data += pair("catastrophe", base_cost=1, cand_cost=25)

    report = gate.evaluate(data, "entroly", "native", 30)
    assert report["median_cost_reduction"] >= gate.MIN_COST_REDUCTION
    assert report["aggregate_cost_reduction"] >= gate.MIN_COST_REDUCTION
    assert report["worst_cost_reduction"] < -gate.MAX_COST_REGRESSION
    assert not report["screening_gate_passed"]


def test_a_candidate_exactly_at_every_threshold_passes():
    # Every quantity lands exactly on its policy boundary: 20% cheaper, 30%
    # fewer input tokens, latency exactly doubled.
    #
    # This failed before `TOLERANCE`, because `1 - .8/1` is 0.19999999999999996
    # and so missed a `>= .20` test. An exactly-25% reduction expressed as .75
    # passed, since .75 is representable -- so the verdict turned on IEEE-754
    # rather than on the stated policy.
    data = []
    for i in range(30):
        data += pair(f"t{i}", base_cost=1, cand_cost=.8, base_tokens=100,
                     cand_tokens=70, base_latency=100,
                     cand_latency=100 * gate.MAX_LATENCY_RATIO)
    report = gate.evaluate(data, "entroly", "native", 30)
    assert report["median_cost_reduction"] < gate.MIN_COST_REDUCTION  # by ~4e-17
    assert report["screening_gate_passed"]


def test_tolerance_does_not_admit_a_real_miss():
    # The slack is 1e-9, not a free pass: a candidate a full percentage point
    # short of the cost threshold is still refused.
    data = []
    for i in range(30):
        data += pair(f"t{i}", base_cost=1, cand_cost=.81)
    report = gate.evaluate(data, "entroly", "native", 30)
    assert not report["screening_gate_passed"]


def test_latency_is_gated_not_merely_reported():
    data = pair("a", base_cost=1, cand_cost=.5, base_latency=100,
                cand_latency=100 * gate.MAX_LATENCY_RATIO + 1)
    report = gate.evaluate(data, "entroly", "native", 1)
    assert report["median_cost_reduction"] >= gate.MIN_COST_REDUCTION
    assert report["median_latency_ratio"] > gate.MAX_LATENCY_RATIO
    assert not report["screening_gate_passed"]


def passing_suite(n):
    data = []
    for i in range(n):
        data += pair(f"t{i}", base_cost=1, cand_cost=.7)
    return data


def test_minimum_task_count_is_enforced_on_a_passing_suite():
    # The original pass test used min_tasks=1, so the production default of 30
    # was never exercised by a suite that would otherwise pass.
    assert gate.evaluate(passing_suite(30), "entroly", "native", 30)["screening_gate_passed"]
    with pytest.raises(ValueError):
        gate.evaluate(passing_suite(29), "entroly", "native", 30)


def test_zero_baseline_tasks_are_counted_not_silently_dropped():
    # A task whose baseline cost is zero has no denominator, so it cannot
    # contribute a per-task reduction. Excluding it must not let the gate pass
    # on fewer comparable tasks than it claims to have run.
    data = passing_suite(30) + pair("free", base_cost=0, cand_cost=0)
    report = gate.evaluate(data, "entroly", "native", 30)
    assert report["tasks"] == 31
    assert report["comparable_cost_tasks"] == 30
    assert report["screening_gate_passed"]

    strict = gate.evaluate(data, "entroly", "native", 31)
    assert strict["comparable_cost_tasks"] == 30
    assert not strict["screening_gate_passed"]
