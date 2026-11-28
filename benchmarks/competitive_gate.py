"""Strict paired evaluation of agent runs (JSON Lines, one record per task/arm).

Run: python benchmarks/competitive_gate.py results.jsonl --candidate entroly --baseline native
Each row requires task, arm, success (bool), input_tokens, output_tokens,
cost_usd, latency_ms, activated (bool). Costs must include retries and tool/model
calls; task success must come from an external evaluator, not model self-report.

A candidate must be better three ways at once, because each check is blind to
what the others catch: on the typical task (per-task medians, since the arms are
paired and a ratio of totals discards that), across the whole suite (aggregate
reductions, since a median cannot see a suite that is cheaper per typical task
and far more expensive in total), and on its worst task (a bounded regression,
since both summaries absorb a lone catastrophe once the suite is large).
"""
import argparse
import json
import math
import statistics

# Policy choices, not measured values. A candidate must clear all of them to be
# worth a closer look; they are strict because this gate exists to discard
# candidates cheaply and a false pass costs a full evaluation.
MIN_COST_REDUCTION = .20
MIN_TOKEN_REDUCTION = .30
# A majority of tasks must improve individually. Without this, a median can be
# carried by a cluster of easy wins while the rest of the suite regresses.
MIN_TASKS_IMPROVED = .50
# No single task may regress cost by more than this. Both summaries above
# absorb a lone catastrophe once the suite is large: at 300 tasks 30% cheaper, a
# task costing 25x leaves the median untouched and still clears the aggregate
# threshold at 0.219.
MAX_COST_REGRESSION = .25
# Latency was previously reported and never gated, so a candidate could pass
# while being arbitrarily slower. 2.0 means the median task may at most double.
MAX_LATENCY_RATIO = 2.0
# Comparison slack, so a verdict turns on policy rather than representability.
# `1 - .8/1` is 0.19999999999999996, so a candidate at exactly the 20% threshold
# failed while an exactly-25% one via .75 (which is representable) passed. The
# thresholds above are policy; IEEE-754 is not, and a boundary that moves with
# the arithmetic is not reproducible for whoever reruns the suite.
TOLERANCE = 1e-9


def evaluate(rows, candidate, baseline, min_tasks=30):
    if candidate == baseline or min_tasks < 1:
        raise ValueError("distinct arms and positive minimum task count required")
    arms = {candidate: {}, baseline: {}}
    for row in rows:
        arm = row["arm"]
        if arm not in arms:
            continue
        task = row["task"]
        if not isinstance(task, str) or not task or task in arms[arm]:
            raise ValueError("invalid or duplicate task: " + str(task))
        for key in ("success", "activated"):
            if type(row[key]) is not bool:
                raise ValueError(key + " must be boolean")
        for key in ("input_tokens", "output_tokens", "cost_usd", "latency_ms"):
            value = row[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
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
    # Paired and aggregate views are both gated, because each is blind to what
    # the other catches and neither is sufficient alone.
    #
    # A ratio of sums -- 1 - sum(candidate)/sum(baseline) -- is dominated by
    # whichever tasks are largest, so one expensive task can carry it while most
    # of the suite regresses: nine tasks 5% worse plus one task 90% better reads
    # as an 89% reduction. Per-task medians refuse that.
    #
    # Medians are blind the other way. Sixteen tasks 25% cheaper and fourteen
    # costing ten times more gives a median of +0.25 with 53% of tasks improved,
    # and bills 5.1x the baseline in total. The aggregate refuses that.
    #
    # Both are pinned by tests; changing either to "or" reopens one of them.
    #
    # Tasks whose baseline is zero are not comparable (no denominator) and are
    # counted rather than silently dropped, so a shrinking sample cannot be
    # mistaken for a clean one.
    def per_task(key):
        return [1 - c[t][key] / b[t][key] for t in c if b[t][key] > 0]
    # Median rather than mean: a per-task reduction is capped at +1 but unbounded
    # below, so a mean is dominated by regressions. The median is also invariant
    # under the monotone reparameterisations someone might propose instead --
    # c/b, or a symmetric log ratio -- so switching to those changes the reported
    # number without changing any verdict.
    def median_or_none(values):
        return statistics.median(values) if values else None
    def improved(values):
        return sum(v > 0 for v in values) / len(values) if values else None

    regressions = sum(b[t]["success"] and not c[t]["success"] for t in c)
    improvements = sum(c[t]["success"] and not b[t]["success"] for t in c)
    activation = total(c, "activated") / n
    cost_each, token_each = per_task("cost_usd"), per_task("input_tokens")
    latency_each = [c[t]["latency_ms"] / b[t]["latency_ms"]
                    for t in c if b[t]["latency_ms"] > 0]
    cost, tokens = median_or_none(cost_each), median_or_none(token_each)
    cost_improved = improved(cost_each)
    worst_cost = min(cost_each) if cost_each else None
    agg_cost, agg_tokens = aggregate("cost_usd"), aggregate("input_tokens")
    latency_ratio = median_or_none(latency_each)
    # Comparable counts are gated too: dropping non-comparable tasks could
    # otherwise satisfy a median on a handful of rows while reporting `tasks: n`.
    enough = len(cost_each) >= min_tasks and len(token_each) >= min_tasks
    # Conservative screening gate, not a statistical superiority claim. No
    # p-value is reported on purpose -- one would invite reading this as the
    # superiority claim the line above disclaims.
    def at_least(value, floor):
        return value is not None and value >= floor - TOLERANCE
    def at_most(value, ceiling):
        return value is not None and value <= ceiling + TOLERANCE
    passed = (regressions == 0 and activation == 1 and enough
              # typical task
              and at_least(cost, MIN_COST_REDUCTION)
              and at_least(tokens, MIN_TOKEN_REDUCTION)
              and at_least(cost_improved, MIN_TASKS_IMPROVED)
              # whole suite
              and at_least(agg_cost, MIN_COST_REDUCTION)
              and at_least(agg_tokens, MIN_TOKEN_REDUCTION)
              # worst task
              and at_least(worst_cost, -MAX_COST_REGRESSION)
              and at_most(latency_ratio, MAX_LATENCY_RATIO))
    return {"tasks": n, "candidate_success_rate": total(c, "success") / n,
            "baseline_success_rate": total(b, "success") / n,
            "regressions": regressions, "improvements": improvements,
            "activation_rate": activation,
            "median_cost_reduction": cost,
            "median_input_token_reduction": tokens,
            "median_output_token_reduction": median_or_none(per_task("output_tokens")),
            "tasks_with_cost_improvement": cost_improved,
            "worst_cost_reduction": worst_cost,
            "comparable_cost_tasks": len(cost_each),
            "comparable_token_tasks": len(token_each),
            "median_latency_ratio": latency_ratio,
            # Total spend avoided. Gated alongside the medians, not instead of
            # them: a median cannot see a suite that is cheaper per typical task
            # and far more expensive overall.
            "aggregate_cost_reduction": agg_cost,
            "aggregate_input_token_reduction": agg_tokens,
            "candidate_median_latency_ms": statistics.median(r["latency_ms"] for r in c.values()),
            "baseline_median_latency_ms": statistics.median(r["latency_ms"] for r in b.values()),
            "screening_gate_passed": passed}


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
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["screening_gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
