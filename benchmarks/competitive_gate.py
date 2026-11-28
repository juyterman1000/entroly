"""Strict paired evaluation of agent runs (JSON Lines, one record per task/arm).

Run: python benchmarks/competitive_gate.py results.jsonl --candidate entroly --baseline native
Each row requires task, arm, success (bool), input_tokens, output_tokens,
cost_usd, latency_ms, activated (bool). Costs must include retries and tool/model
calls; task success must come from an external evaluator, not model self-report.

A candidate must be better several ways at once, because each check is blind to
what the others catch. The report names every check that failed in
`failed_checks`, so a rejection says why rather than leaving an operator to
infer it from a screen of healthy-looking numbers.

Two properties are worth stating because they are easy to get wrong:

*Paired, not aggregated -- and also aggregated.* The arms share a task set, so
cost and token reductions are computed per task and summarised by median: a
ratio of totals is dominated by whichever tasks are largest, and nine tasks 5%
worse plus one task 90% better reads as an 89% reduction. But a median is blind
the other way -- sixteen tasks 25% cheaper and fourteen costing ten times more
gives a median of +0.25 while billing 5.1x the baseline -- so the totals are
gated too. Neither view is sufficient alone.

*Materiality, not pure ratio.* A per-task ratio has no sense of scale, which
breaks a worst-case bound in both directions. A task whose baseline cost is a
millionth of a dollar can veto a candidate that is 60% cheaper everywhere
(and because the bound is a minimum over tasks, running a *larger* benchmark
then makes a true win *more* likely to be discarded). Meanwhile a task whose
baseline is zero has no ratio at all, so it was invisible to every per-task
check while its spend still landed in the totals -- hiding arbitrary cost,
tokens and latency behind a `worst_cost_reduction` of +0.9. Worst-case bounds
therefore apply to *material* tasks, and a non-comparable task whose candidate
spend is material is an outright violation.

Ties count as non-improvements: `tasks_with_cost_improvement` requires a real
reduction, so a candidate that merely matches the baseline on most tasks does
not clear `MIN_TASKS_IMPROVED`. That is deliberate for a screening gate.
"""
import argparse
import json
import math
import statistics
import unicodedata

# Policy choices, not measured values. A candidate must clear all of them to be
# worth a closer look; they are strict because this gate exists to discard
# candidates cheaply and a false pass costs a full evaluation.
MIN_COST_REDUCTION = .20
MIN_TOKEN_REDUCTION = .30
# A majority of tasks must improve individually. Without this, a median can be
# carried by a cluster of easy wins while the rest of the suite regresses.
MIN_TASKS_IMPROVED = .50
# ...and a cap on how many may regress at all. `MAX_COST_REGRESSION` bounds the
# *depth* of one regression; without this, nearly half the suite could sit
# exactly on that floor and still pass.
MAX_TASKS_REGRESSED = .10
# No single material task may regress cost or input tokens by more than this.
# Both summaries absorb a lone catastrophe once the suite is large: at 300 tasks
# 30% cheaper, a task costing 25x leaves the median untouched and still clears
# the aggregate threshold at 0.219.
MAX_COST_REGRESSION = .25
# Latency is bounded at the worst task, not just the median: gating the median
# alone let just under half the suite be arbitrarily slower.
MAX_LATENCY_RATIO = 2.0
# A task counts for worst-case bounds once its baseline cost reaches this
# fraction of the suite's median baseline cost. Below it, a ratio is noise
# amplification rather than signal.
MATERIALITY_FRACTION = .01
# Metrics above this are rejected rather than arithmetic'd. JSON integers are
# unbounded, and `math.isfinite(10**401)` raises OverflowError while a sum of
# 1e308 values silently becomes inf -- both of which produced a crash or a
# non-serialisable report rather than a verdict.
MAX_METRIC = 1e15
# Comparison slack, so a verdict turns on policy rather than representability.
# `1 - .8/1` is 0.19999999999999996, so a candidate at exactly the 20% threshold
# failed while an exactly-25% one via .75 (which is representable) passed. The
# thresholds above are policy; IEEE-754 is not, and a boundary that moves with
# the arithmetic is not reproducible for whoever reruns the suite.
TOLERANCE = 1e-9

_METRICS = ("input_tokens", "output_tokens", "cost_usd", "latency_ms")


def _task_key(task):
    """Normalised task identity.

    Raw string equality let one task be cloned under names differing only by a
    trailing or zero-width space, which satisfies `min_tasks` invisibly -- and
    `min_tasks` is the only sample-size protection here.
    """
    if not isinstance(task, str):
        raise ValueError("invalid task: " + str(task))
    # Format characters are dropped, not just stripped. U+200B/U+200C/U+FEFF are
    # Unicode category Cf: `str.isspace()` is False for them and NFKC leaves
    # them intact, so `.strip()` alone let `"a"` and `"a​"` be two tasks
    # that look identical in any report.
    key = unicodedata.normalize("NFKC", task)
    key = "".join(ch for ch in key if unicodedata.category(ch) != "Cf").strip()
    if not key:
        raise ValueError("invalid task: " + str(task))
    return key


def evaluate(rows, candidate, baseline, min_tasks=30):
    if candidate == baseline or min_tasks < 1:
        raise ValueError("distinct arms and positive minimum task count required")
    arms = {candidate: {}, baseline: {}}
    for row in rows:
        arm = row["arm"]
        if arm not in arms:
            continue
        task = _task_key(row["task"])
        if task in arms[arm]:
            raise ValueError("duplicate task: " + task)
        for key in ("success", "activated"):
            if type(row[key]) is not bool:
                raise ValueError(key + " must be boolean")
        for key in _METRICS:
            value = row[key]
            if type(value) not in (int, float):
                raise ValueError("invalid metric: " + key)
            # Magnitude before isfinite: `math.isfinite` raises on a huge int.
            if not -MAX_METRIC <= value <= MAX_METRIC:
                raise ValueError("metric out of range: " + key)
            if not math.isfinite(value) or value < 0:
                raise ValueError("invalid metric: " + key)
            if key.endswith("_tokens") and int(value) != value:
                raise ValueError("token counts must be integral")
        arms[arm][task] = row
    c, b = arms[candidate], arms[baseline]
    if c.keys() != b.keys() or len(c) < min_tasks:
        raise ValueError("incomplete pairing or insufficient tasks")
    n = len(c)

    def total(arm, key):
        return sum(row[key] for row in arm.values())
    def aggregate(key):
        base = total(b, key)
        return None if base == 0 else 1 - total(c, key) / base
    def per_task(key):
        return [1 - c[t][key] / b[t][key] for t in c if b[t][key] > 0]
    # Median rather than mean: a per-task reduction is capped at +1 but unbounded
    # below, so a mean is dominated by regressions. The median is also invariant
    # under the monotone reparameterisations someone might propose instead --
    # c/b, or a symmetric log ratio -- so switching to those changes the reported
    # number without changing any verdict.
    def median_or_none(values):
        return statistics.median(values) if values else None
    def fraction(values, predicate):
        return sum(1 for v in values if predicate(v)) / len(values) if values else None

    costs = [b[t]["cost_usd"] for t in c if b[t]["cost_usd"] > 0]
    floor = MATERIALITY_FRACTION * statistics.median(costs) if costs else 0.0
    material = [t for t in c if b[t]["cost_usd"] >= floor and b[t]["cost_usd"] > 0]

    def worst_material(key):
        values = [1 - c[t][key] / b[t][key] for t in material if b[t][key] > 0]
        return min(values) if values else None
    # A task with no comparable baseline contributes no ratio, so it cannot be
    # caught by any check above. Spending a material amount against a zero
    # baseline is a pure addition and is treated as a violation outright.
    unpriced = sorted(t for t in c
                      if b[t]["cost_usd"] <= 0 and c[t]["cost_usd"] >= floor > 0)

    cost_each, token_each = per_task("cost_usd"), per_task("input_tokens")
    latency_each = [c[t]["latency_ms"] / b[t]["latency_ms"]
                    for t in c if b[t]["latency_ms"] > 0]
    report = {
        "tasks": n,
        "candidate_success_rate": total(c, "success") / n,
        "baseline_success_rate": total(b, "success") / n,
        "regressions": sum(b[t]["success"] and not c[t]["success"] for t in c),
        "improvements": sum(c[t]["success"] and not b[t]["success"] for t in c),
        "activation_rate": total(c, "activated") / n,
        "median_cost_reduction": median_or_none(cost_each),
        "median_input_token_reduction": median_or_none(token_each),
        "median_output_token_reduction": median_or_none(per_task("output_tokens")),
        "tasks_with_cost_improvement": fraction(cost_each, lambda v: v > TOLERANCE),
        "tasks_with_cost_regression": fraction(cost_each, lambda v: v < -TOLERANCE),
        "worst_material_cost_reduction": worst_material("cost_usd"),
        "worst_material_token_reduction": worst_material("input_tokens"),
        "material_tasks": len(material),
        "unpriced_candidate_spend_tasks": unpriced,
        "comparable_cost_tasks": len(cost_each),
        "comparable_token_tasks": len(token_each),
        "median_latency_ratio": median_or_none(latency_each),
        "max_latency_ratio": max(latency_each) if latency_each else None,
        # Total spend avoided. Gated alongside the medians, not instead of them.
        "aggregate_cost_reduction": aggregate("cost_usd"),
        "aggregate_input_token_reduction": aggregate("input_tokens"),
        "candidate_median_latency_ms": statistics.median(r["latency_ms"] for r in c.values()),
        "baseline_median_latency_ms": statistics.median(r["latency_ms"] for r in b.values()),
    }

    def at_least(key, floor_):
        value = report[key]
        return value is not None and value >= floor_ - TOLERANCE
    def at_most(key, ceiling):
        value = report[key]
        return value is not None and value <= ceiling + TOLERANCE

    # Conservative screening gate, not a statistical superiority claim. No
    # p-value is reported on purpose -- one would invite reading this as the
    # superiority claim the line above disclaims.
    failed = []
    if report["regressions"]:
        failed.append("success_regressions")
    # A candidate that answers nothing is maximally "efficient": with both arms
    # failing every task there are no regressions and every reduction is
    # perfect. Require it to be at least as correct as the baseline, and to
    # solve something. An absolute success floor is a separate product decision.
    if report["candidate_success_rate"] < report["baseline_success_rate"] - TOLERANCE:
        failed.append("success_rate_below_baseline")
    if report["candidate_success_rate"] <= 0:
        failed.append("no_successful_tasks")
    if report["activation_rate"] < 1:
        failed.append("incomplete_activation")
    # Non-comparable tasks are excluded from every per-task statistic, so the
    # count that backs those statistics is gated rather than `tasks`.
    if len(cost_each) < min_tasks or len(token_each) < min_tasks:
        failed.append("insufficient_comparable_tasks")
    if unpriced:
        failed.append("unpriced_candidate_spend")
    if not at_least("median_cost_reduction", MIN_COST_REDUCTION):
        failed.append("median_cost_reduction")
    if not at_least("median_input_token_reduction", MIN_TOKEN_REDUCTION):
        failed.append("median_input_token_reduction")
    # Output tokens are gated too: shrinking the prompt while the model rambles
    # is the canonical compression failure, and cost_usd is independently
    # submitted data that need not reflect it.
    if not at_least("median_output_token_reduction", 0.0):
        failed.append("output_tokens_regressed")
    if not at_least("tasks_with_cost_improvement", MIN_TASKS_IMPROVED):
        failed.append("too_few_tasks_improved")
    if not at_most("tasks_with_cost_regression", MAX_TASKS_REGRESSED):
        failed.append("too_many_tasks_regressed")
    if not at_least("aggregate_cost_reduction", MIN_COST_REDUCTION):
        failed.append("aggregate_cost_reduction")
    if not at_least("aggregate_input_token_reduction", MIN_TOKEN_REDUCTION):
        failed.append("aggregate_input_token_reduction")
    if not at_least("worst_material_cost_reduction", -MAX_COST_REGRESSION):
        failed.append("worst_material_cost_regression")
    if not at_least("worst_material_token_reduction", -MAX_COST_REGRESSION):
        failed.append("worst_material_token_regression")
    if not at_most("max_latency_ratio", MAX_LATENCY_RATIO):
        failed.append("latency_regressed")
    # Fail closed on anything non-finite rather than trusting comparisons to
    # reject it: a non-finite statistic also makes the report unserialisable,
    # which previously surfaced as a crash on a *passing* verdict.
    if any(isinstance(v, float) and not math.isfinite(v) for v in report.values()):
        failed.append("non_finite_statistic")

    report["failed_checks"] = failed
    report["screening_gate_passed"] = not failed
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--min-tasks", type=int, default=30)
    args = parser.parse_args()
    try:
        with open(args.results, encoding="utf-8") as stream:
            report = evaluate((json.loads(line) for line in stream if line.strip()),
                              args.candidate, args.baseline, args.min_tasks)
        # Serialisation inside the guard: a non-serialisable report used to
        # raise here and exit 1, which is the same code as a clean rejection.
        rendered = json.dumps(report, indent=2, allow_nan=False)
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError) as exc:
        # Exit 2, distinct from a gate failure. A CI step branching on the exit
        # code must not read a crash as "the candidate failed".
        parser.error(str(exc))
    print(rendered)
    return 0 if report["screening_gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
