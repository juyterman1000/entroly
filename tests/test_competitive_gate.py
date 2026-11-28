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
    assert report["worst_material_cost_reduction"] < -gate.MAX_COST_REGRESSION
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


# ── Red-team findings ────────────────────────────────────────────────
#
# Each of these described data the gate graded wrongly. They are kept as named
# tests so the specific attack, not merely the current output, stays pinned.


def test_a_candidate_that_solves_nothing_is_refused():
    # The worst false pass found: with both arms failing every task there are no
    # success regressions and every efficiency metric is perfect, so a candidate
    # that emits nothing scored a clean pass. A broken external evaluator
    # returning False everywhere produces exactly this shape.
    data = []
    for i in range(30):
        data += pair(f"t{i}", base_cost=1, cand_cost=0, base_tokens=1000,
                     cand_tokens=0, base_latency=1000, cand_latency=1,
                     base_success=False, cand_success=False)
    report = gate.evaluate(data, "entroly", "native", 30)
    assert report["regressions"] == 0
    assert report["median_cost_reduction"] == 1.0
    assert "no_successful_tasks" in report["failed_checks"]
    assert not report["screening_gate_passed"]


def test_candidate_may_not_be_less_correct_than_the_baseline():
    data = []
    for i in range(15):
        data += pair(f"ok{i}", base_cost=1, cand_cost=.5)
    for i in range(15):
        data += pair(f"hard{i}", base_cost=1, cand_cost=.5,
                     base_success=False, cand_success=False)
    # Baseline solves 15/30 and the candidate solves the same 15: acceptable.
    assert gate.evaluate(data, "entroly", "native", 30)["screening_gate_passed"]
    # Now the candidate loses one the baseline solved.
    data[1]["success"] = False
    report = gate.evaluate(data, "entroly", "native", 30)
    assert "success_regressions" in report["failed_checks"]


def test_a_zero_baseline_task_cannot_hide_material_candidate_spend():
    """A non-comparable task was invisible to every per-task check.

    `per_task` filters on a positive baseline, so a task where the baseline
    spent nothing contributed no ratio -- not to the median, not to the improved
    fraction, and not to the worst-case bound that exists to catch exactly this.
    Its spend still landed in the totals, so it only needed suite headroom.

    The attack: 2000 dollars, 170k input tokens and 11.5 days of wall clock
    against a zero baseline, while the worst-case field reported +0.9.
    """
    data = []
    for i in range(30):
        data += pair(f"t{i}", base_cost=100, cand_cost=10,
                     base_tokens=10000, cand_tokens=1000)
    data += pair("free_baseline", base_cost=0, cand_cost=2000,
                 base_tokens=0, cand_tokens=170000,
                 base_latency=0, cand_latency=10 ** 9)

    report = gate.evaluate(data, "entroly", "native", 30)
    assert report["comparable_cost_tasks"] == 30
    assert report["worst_material_cost_reduction"] == pytest.approx(.9)
    assert report["unpriced_candidate_spend_tasks"] == ["free_baseline"]
    assert "unpriced_candidate_spend" in report["failed_checks"]
    assert not report["screening_gate_passed"]


def test_a_trivial_baseline_cannot_veto_a_genuine_win():
    """The false fail, and the mirror of the test above.

    `min(1 - c/b)` has no sense of scale, so a task whose baseline cost was a
    millionth of a dollar dominated the verdict. Worse, being a minimum over
    tasks, the rejection rate *rose* with suite size: a candidate 50% cheaper in
    expectation passed 74.8% of the time at 30 tasks and 4.3% at 300. Running
    the more informative benchmark made a true win likelier to be discarded.

    Materiality fixes it -- the trivial task is excluded from worst-case bounds
    while still counting in the totals.
    """
    data = []
    for i in range(30):
        data += pair(f"t{i}", base_cost=1.0, cand_cost=.40)
    data += pair("trivial", base_cost=1e-6, cand_cost=2e-6)

    report = gate.evaluate(data, "entroly", "native", 30)
    assert report["median_cost_reduction"] == pytest.approx(.6)
    assert report["material_tasks"] == 30
    assert report["screening_gate_passed"]


def test_latency_is_bounded_at_the_worst_task_not_the_median():
    # Gating only the median left just under half the suite free to be
    # arbitrarily slower: 15 of 31 tasks at 1000x passed with a median of 1.0.
    data = []
    for i in range(16):
        data += pair(f"same{i}", base_cost=1, cand_cost=.7,
                     base_latency=100, cand_latency=100)
    for i in range(15):
        data += pair(f"slow{i}", base_cost=1, cand_cost=.7,
                     base_latency=100, cand_latency=100000)
    report = gate.evaluate(data, "entroly", "native", 30)
    assert report["median_latency_ratio"] == pytest.approx(1.0)
    assert report["max_latency_ratio"] == pytest.approx(1000.0)
    assert "latency_regressed" in report["failed_checks"]
    assert not report["screening_gate_passed"]


def test_output_token_blowup_is_refused():
    # The canonical compression failure: shrink the prompt and the model
    # rambles. `output_tokens` was reported and never gated, and `cost_usd` is
    # independently submitted data that need not reflect it.
    data = []
    for i in range(30):
        rows_ = pair(f"t{i}", base_cost=1, cand_cost=.7)
        rows_[1]["output_tokens"] = 2000
        data += rows_
    report = gate.evaluate(data, "entroly", "native", 30)
    assert report["median_output_token_reduction"] == pytest.approx(-99.0)
    assert "output_tokens_regressed" in report["failed_checks"]


def test_frequent_shallow_regressions_are_refused():
    # MAX_COST_REGRESSION bounds the depth of one regression, never how many.
    # Just under half the suite could sit exactly on that floor and pass.
    data = []
    for i in range(16):
        data += pair(f"win{i}", base_cost=1, cand_cost=.3, cand_tokens=50)
    for i in range(15):
        data += pair(f"edge{i}", base_cost=1, cand_cost=1.25, cand_tokens=69)
    report = gate.evaluate(data, "entroly", "native", 30)
    assert report["tasks_with_cost_regression"] > gate.MAX_TASKS_REGRESSED
    assert "too_many_tasks_regressed" in report["failed_checks"]


def test_input_token_blowup_on_one_task_is_bounded():
    # Worst-case bounds covered cost but not tokens, so a task reading 21x the
    # baseline's input tokens had no per-task limit.
    data = []
    for i in range(30):
        data += pair(f"t{i}", base_cost=1, cand_cost=.5,
                     base_tokens=100, cand_tokens=1)
    data += pair("blowup", base_cost=1, cand_cost=1.0,
                 base_tokens=100, cand_tokens=2100)
    report = gate.evaluate(data, "entroly", "native", 30)
    assert report["worst_material_token_reduction"] < -gate.MAX_COST_REGRESSION
    assert "worst_material_token_regression" in report["failed_checks"]


def test_task_names_differing_only_by_invisible_space_are_rejected():
    # min_tasks is the only sample-size protection, and raw string equality let
    # one task be cloned under names separated by a zero-width space.
    data = pair("a", base_cost=1, cand_cost=.7)
    data += pair("a​", base_cost=1, cand_cost=.7)
    with pytest.raises(ValueError):
        gate.evaluate(data, "entroly", "native", 1)


def test_oversized_metrics_are_rejected_rather_than_crashing():
    # `math.isfinite(10**401)` raises OverflowError, and a sum of 1e308 values
    # becomes inf. Both escaped the CLI's except-list and exited 1 -- the same
    # code as a clean rejection.
    for value in (10 ** 401, 1e308):
        data = pair("a", base_cost=1, cand_cost=.7)
        data[0]["cost_usd"] = value
        with pytest.raises(ValueError):
            gate.evaluate(data, "entroly", "native", 1)


def test_a_passing_report_is_always_serialisable():
    """A passing verdict used to be able to crash the CLI.

    `statistics.median` of an even-length list averages the middle two, so two
    tasks at 1.5e308 latency produced `inf` in the report. The gate passed, then
    `json.dumps(allow_nan=False)` raised outside the try block and the process
    exited 1 with empty stdout -- indistinguishable from a rejection.
    """
    import json as _json
    data = pair("a", base_cost=1, cand_cost=.5, base_latency=1.5e308,
                cand_latency=1.5e308)
    data += pair("b", base_cost=1, cand_cost=.5, base_latency=1.5e308,
                 cand_latency=1.5e308)
    with pytest.raises(ValueError):
        gate.evaluate(data, "entroly", "native", 1)

    report = gate.evaluate(passing_suite(30), "entroly", "native", 30)
    assert report["screening_gate_passed"]
    _json.dumps(report, allow_nan=False)


def test_a_rejection_names_its_failed_checks():
    # An operator previously saw eighteen healthy numbers and a bare `false`.
    report = gate.evaluate(passing_suite(30), "entroly", "native", 30)
    assert report["failed_checks"] == []
    # A break-even task is NOT a failure (it neither improves nor regresses), so
    # the rejection here is driven by a real regression on one task.
    data = passing_suite(30)
    data[1]["cost_usd"] = 2
    report = gate.evaluate(data, "entroly", "native", 30)
    assert "worst_material_cost_regression" in report["failed_checks"]
    assert not report["screening_gate_passed"]
