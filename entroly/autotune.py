"""
Entroly Autotune -- Autonomous Self-Tuning Loop
==============================================

Keep/discard experimentation loop to autonomously improve Entroly's
hyperparameters. Each iteration mutates one parameter in tuning_config.json,
evaluates the result on a fixed benchmark suite, and keeps improvements.

For Entroly, the loop maps to:
  - The mutable surface  = project-scoped learning_tuning_config.json
  - The evaluation step  = running optimize_context() on benchmark cases
  - The objective metric = context_efficiency (information_retained / tokens_used)
  - The keep/discard     = compare efficiency, keep improvements, revert regressions

Each iteration takes seconds on CPU, so ~1000 experiments run overnight.

Usage:
    python -m entroly.autotune                    # Run 100 iterations
    python -m entroly.autotune --iterations 500   # Run 500 iterations
    python -m entroly.autotune --bench-only       # Just evaluate current config
    python -m entroly.autotune --time-budget 60   # Max seconds per iteration

Single-file mutation discipline:
  - Only the project's learning_tuning_config.json is modified
  - bench/cases.json is read-only (the fixed validation set)
  - This file (autotune.py) is read-only (the evaluation harness)
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import os
import random
import re
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import writable_tuning_config_path

logger = logging.getLogger("entroly")


def _log(msg: str = "") -> None:
    """Print to stderr so autotune output never corrupts MCP stdio transport."""
    print(msg, file=sys.stderr)


# -- Constants ---------------------------------------------------------------

BENCH_DIR = Path(__file__).parent.parent / "bench"
CASES_PATH = BENCH_DIR / "cases.json"
LEGACY_CONFIG_PATH = BENCH_DIR / "tuning_config.json"
RESULTS_PATH = BENCH_DIR / "results.tsv"

# Fixed time budget per benchmark evaluation.
# Iterations exceeding this are auto-discarded (poor configs stall the loop).
DEFAULT_TIME_BUDGET_SECS = 5.0
# Common-random-number seed used for fair, repeatable config comparisons.
# Per-case seeds are derived from this value and the stable case ID.
AUTOTUNE_BENCHMARK_SEED = 0xE17A0B1

# Parameters and their mutation ranges
TUNABLE_PARAMS = {
    "weight_recency":       (0.05, 0.80),
    "weight_frequency":     (0.05, 0.80),
    "weight_semantic_sim":  (0.05, 0.80),
    "weight_entropy":       (0.05, 0.80),
    "decay_half_life_turns": (5, 50),
    "min_relevance_threshold": (0.01, 0.20),
    "exploration_rate":     (0.0, 0.3),
}


@dataclass
class BenchResult:
    """Result of running the benchmark suite with a given config."""
    context_efficiency: float
    recall_accuracy: float
    avg_wall_time_ms: float
    total_tokens_used: int
    total_information: float
    per_case: list[dict[str, Any]] = field(default_factory=list)


def load_cases() -> list[dict[str, Any]]:
    """Load the fixed benchmark cases (read-only val set).

    Returns empty list if the file doesn't exist (pip-install mode).
    """
    if not CASES_PATH.exists():
        return []
    with open(CASES_PATH) as f:
        return json.load(f)


def runtime_config_path(*, read_only: bool = False) -> Path:
    """Return the project-local state file used by runtime learning."""
    return writable_tuning_config_path(read_only=read_only).with_name("learning_tuning_config.json")


def _default_runtime_config() -> dict[str, Any]:
    return {
        "weight_recency": 0.30,
        "weight_frequency": 0.25,
        "weight_semantic_sim": 0.25,
        "weight_entropy": 0.20,
    }


def _is_runtime_config(config: Any) -> bool:
    return isinstance(config, dict) and any(key in config for key in TUNABLE_PARAMS)


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load project-scoped runtime learning state.

    Older builds wrote the flat runtime schema into the benchmark harness file.
    Migrate only that legacy flat schema; never consume the benchmark's nested
    schema as runtime learning state.
    """
    default_target = runtime_config_path()
    target = Path(config_path) if config_path is not None else default_target
    if target.exists():
        try:
            config = json.loads(target.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("runtime tuning config at %s is unreadable: %s", target, exc)
            return _default_runtime_config()
        if _is_runtime_config(config):
            return config
        logger.warning("runtime tuning config at %s has an incompatible schema", target)
        return _default_runtime_config()

    if target == default_target and LEGACY_CONFIG_PATH.exists():
        try:
            legacy = json.loads(LEGACY_CONFIG_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            legacy = None
        if _is_runtime_config(legacy) and "weights" not in legacy:
            save_config(legacy, target)
            logger.info(
                "migrated legacy runtime tuning config from %s to %s",
                LEGACY_CONFIG_PATH,
                target,
            )
            return legacy

    return _default_runtime_config()


def save_config(config: dict[str, Any], config_path: Path | None = None) -> None:
    """Atomically persist project-scoped runtime learning state."""
    target = Path(config_path) if config_path is not None else runtime_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=target.parent, delete=False, suffix=".tmp"
        ) as handle:
            json.dump(config, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            temp_path = Path(handle.name)
        os.replace(temp_path, target)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)


def evaluate(
    config: dict[str, Any],
    cases: list[dict[str, Any]],
    time_budget: float = DEFAULT_TIME_BUDGET_SECS,
    benchmark_seed: int | None = None,
) -> BenchResult:
    """
    Run the benchmark suite with a given config.

    Fixed time budget evaluation: if any single case exceeds time_budget seconds,
    the entire run is marked as failed.
    """
    try:
        from entroly_core import EntrolyEngine
    except ImportError:
        # "not available" is true but useless: it does not say whether the core
        # is absent, a release behind, or missing a symbol, and those have
        # different fixes. `native_status_message` reads the actual state and
        # carries the required version from MIN_ENTROLY_CORE_VERSION.
        from .native_status import CORE_SYMBOLS, native_status, native_status_message

        reason = native_status_message(
            native_status(CORE_SYMBOLS), feature="Autotune evaluation"
        )
        _log(f"ERROR: {reason}")
        raise RuntimeError(reason) from None

    total_information = 0.0
    total_tokens_used = 0
    correct_selections = 0
    total_expected = 0
    wall_times: list[float] = []
    per_case: list[dict[str, Any]] = []

    for case in cases:
        engine = EntrolyEngine(
            w_recency=config.get("weight_recency", 0.30),
            w_frequency=config.get("weight_frequency", 0.25),
            w_semantic=config.get("weight_semantic_sim", 0.25),
            w_entropy=config.get("weight_entropy", 0.20),
            decay_half_life=config.get("decay_half_life_turns", 15),
            min_relevance=config.get("min_relevance_threshold", 0.05),
            exploration_rate=config.get("exploration_rate", 0.1),
        )
        if benchmark_seed is not None:
            set_benchmark_seed = getattr(engine, "set_benchmark_seed", None)
            if not callable(set_benchmark_seed):
                raise RuntimeError(
                    "native engine lacks set_benchmark_seed; rebuild entroly_core "
                    "before running reproducible autotune"
                )
            case_identity = str(case.get("id", ""))
            digest = hashlib.sha256(
                f"{int(benchmark_seed)}:{case_identity}".encode("utf-8")
            ).digest()
            case_seed = int.from_bytes(digest[:8], "big") or 1
            set_benchmark_seed(case_seed)

        for frag_data in case["fragments"]:
            engine.ingest(
                frag_data["content"],
                frag_data["source"],
                frag_data["token_count"],
                False,
            )

        t0 = time.perf_counter()
        opt_result = engine.optimize(case["token_budget"], case["query"])
        t1 = time.perf_counter()
        wall_ms = (t1 - t0) * 1000

        if wall_ms > time_budget * 1000:
            return BenchResult(
                context_efficiency=0.0, recall_accuracy=0.0,
                avg_wall_time_ms=wall_ms, total_tokens_used=0,
                total_information=0.0,
                per_case=[{"case_id": case["id"], "status": "timeout",
                           "wall_ms": wall_ms}],
            )

        wall_times.append(wall_ms)

        selected = opt_result["selected"]
        case_tokens = 0
        selected_sources: set[str] = set()
        for item in selected:
            tokens = item["token_count"]
            if type(tokens) is not int or tokens < 0:
                raise ValueError("autotune received an invalid selected token count")
            case_tokens += tokens
            # A pointer or partial representation can save context, but its
            # source label alone does not prove the expected evidence was kept.
            if item["variant"] == "full":
                selected_sources.add(item["source"])

        expected_sources = {
            f["source"] for f in case["fragments"] if f.get("expected_selected")
        }
        hits = len(selected_sources & expected_sources)
        total_expected += len(expected_sources)
        correct_selections += hits
        case_info = float(hits)
        total_tokens_used += case_tokens
        total_information += case_info

        per_case.append({
            "case_id": case["id"],
            "recall": hits / len(expected_sources) if expected_sources else 1.0,
            "tokens_used": case_tokens,
            "wall_ms": round(wall_ms, 2),
            "selected": sorted(selected_sources),
        })

    ctx_eff = total_information / max(total_tokens_used, 1)
    recall_acc = correct_selections / max(total_expected, 1)
    avg_wall = sum(wall_times) / max(len(wall_times), 1)

    return BenchResult(
        context_efficiency=ctx_eff,
        recall_accuracy=recall_acc,
        avg_wall_time_ms=avg_wall,
        total_tokens_used=total_tokens_used,
        total_information=total_information,
        per_case=per_case,
    )


def _benchmark_rejection(
    candidate: BenchResult, incumbent: BenchResult, cases: list[dict[str, Any]],
) -> str | None:
    """Validate the paired observations and preserve previously retrieved evidence."""
    baseline = {row.get("case_id"): row for row in incumbent.per_case}
    proposed = {row.get("case_id"): row for row in candidate.per_case}
    expected_ids = {case["id"] for case in cases}
    for result, observations in ((incumbent, baseline), (candidate, proposed)):
        measurements = (
            result.recall_accuracy, result.context_efficiency,
            result.avg_wall_time_ms, result.total_information,
        )
        if (any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1e12
                for value in measurements)
                or result.recall_accuracy > 1
                or type(result.total_tokens_used) is not int or result.total_tokens_used < 0):
            return "invalid_benchmark_measurement"
        if any(row.get("status") == "timeout" for row in result.per_case):
            return "benchmark_timeout"
        if (len(observations) != len(result.per_case)
                or len(expected_ids) != len(cases)
                or observations.keys() != expected_ids):
            return "incomplete_benchmark"

    for case in cases:
        before, after = baseline[case["id"]], proposed[case["id"]]
        required = {frag["source"] for frag in case["fragments"] if frag.get("expected_selected")}
        for row in (before, after):
            if not (isinstance(row.get("selected"), list)
                    and all(isinstance(source, str) for source in row["selected"])
                    and type(row.get("tokens_used")) is int and row["tokens_used"] >= 0):
                return "incomplete_benchmark"
            if row["tokens_used"] > case["token_budget"]:
                return "benchmark_budget_exceeded"
        if not (required.intersection(before["selected"]) <= set(after["selected"])):
            return "benchmark_evidence_lost"
    return None


def mutate_config(config: dict[str, Any], *, parameters: int = 1) -> dict[str, Any]:
    """Perturb one or two parameters, then normalize the base weights."""
    if parameters not in (1, 2):
        raise ValueError("mutation must perturb one or two parameters")
    names = list(TUNABLE_PARAMS)
    selected = [random.choice(names)] if parameters == 1 else random.sample(names, 2)
    new_config = dict(config)
    for param in selected:
        lo, hi = TUNABLE_PARAMS[param]
        current = new_config.get(param, (lo + hi) / 2)
        if isinstance(lo, int):
            new_val = max(lo, min(hi, int(current) + random.randint(-3, 3)))
        else:
            new_val = current + random.gauss(0, (hi - lo) * 0.10)
            new_val = max(lo, min(hi, round(new_val, 4)))
        new_config[param] = new_val

    weight_keys = ["weight_recency", "weight_frequency",
                   "weight_semantic_sim", "weight_entropy"]
    weight_sum = sum(new_config.get(k, 0.25) for k in weight_keys)
    if weight_sum > 0:
        for k in weight_keys:
            new_config[k] = round(new_config.get(k, 0.25) / weight_sum, 4)

    new_config["_mutated_param"] = ",".join(selected)
    return new_config


def composite_score(result: BenchResult, config: dict[str, Any] | None = None,
                    defaults: dict[str, Any] | None = None,
                    drift_weight: float = 0.1) -> float:
    """Single metric: efficiency + recall - config drift penalty.

    Adds a drift penalty that penalises configs straying from defaults
    (prevents adversarial parameter regions).

    composite = 0.6·recall + 0.4·efficiency×100 - drift_weight·drift²×100
    """
    base = 0.6 * result.recall_accuracy + 0.4 * result.context_efficiency * 100

    if config is None or defaults is None or drift_weight <= 0:
        return base

    drift_sq = 0.0
    count = 0
    for key, (lo, hi) in TUNABLE_PARAMS.items():
        if key in config and key in defaults:
            span = max(float(hi) - float(lo), 1e-9)
            delta = (float(config[key]) - float(defaults.get(key, config[key]))) / span
            drift_sq += delta * delta
            count += 1

    if count > 0:
        drift = (drift_sq / count) ** 0.5
        return base - drift_weight * drift * drift * 100
    return base


def _history_config(config: dict[str, Any]) -> dict[str, Any]:
    """Only the benchmark's parameter surface belongs in local history."""
    return {key: config[key] for key in TUNABLE_PARAMS if key in config}


def _history_metrics(result: BenchResult) -> dict[str, Any]:
    return {
        "recall_accuracy": float(result.recall_accuracy),
        "context_efficiency": float(result.context_efficiency),
        "avg_wall_time_ms": float(result.avg_wall_time_ms),
        "total_tokens_used": result.total_tokens_used,
        "timed_out": any(case.get("status") == "timeout" for case in result.per_case),
    }


def _native_history_fingerprint() -> str:
    """Commit to loaded native bytes, including package extension modules."""
    from .improvement_history import digest
    from .native_status import native_status

    status = native_status()
    paths: set[Path] = set()
    if status.path:
        module_path = Path(status.path)
        paths.add(module_path)
        if module_path.name == "__init__.py":
            paths.update(path for path in module_path.parent.rglob("*")
                         if path.suffix.lower() in {".pyd", ".so"})
    if status.module is not None:
        for value in vars(status.module).values():
            path = getattr(value, "__file__", None)
            if isinstance(path, str) and Path(path).suffix.lower() in {".pyd", ".so"}:
                paths.add(Path(path))
    # Paths and source never leave this function; only byte commitments persist.
    return digest({
        "available": status.available,
        "version": status.version,
        "import_failed": status.import_failed,
        "files": sorted(hashlib.sha256(path.read_bytes()).hexdigest() for path in paths),
    })


class _BenchmarkHistory:
    """Best-effort proposal memory, never authority to promote a config.

    These records describe benchmark gates, not activation or semantic quality.
    A failed history operation disables avoidance for this session and is visible.
    """

    def __init__(self, config_path: Path, cases: list[dict[str, Any]],
                 objective: str, time_budget: float,
                 defaults: dict[str, Any] | None = None):
        self.error: str | None = None
        self._history = None
        self.scope: dict[str, Any] = {}
        try:
            from .improvement_history import ImprovementHistory, digest

            self.scope = {
                "cases_sha256": digest(cases),
                "evaluator_sha256": digest({
                    "autotune_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "evaluate_sha256": hashlib.sha256(
                        inspect.getsource(evaluate).encode("utf-8")
                    ).hexdigest(),
                    "time_budget": time_budget,
                    "defaults": _history_config(defaults or {}),
                }),
                "native_sha256": _native_history_fingerprint(),
                "seed": AUTOTUNE_BENCHMARK_SEED,
                "objective": objective,
            }
            self._history = ImprovementHistory(Path(config_path).parent)
        except Exception as exc:
            self._failed("initialize", exc)

    def _failed(self, operation: str, exc: Exception) -> None:
        self.error = f"history_{operation}_{type(exc).__name__}"
        self._history = None
        logger.warning("autotune improvement history unavailable: %s", self.error)

    def rejected(self, incumbent: dict[str, Any]) -> set[str]:
        if self._history is None:
            return set()
        try:
            return self._history.rejected_candidates(
                scope=self.scope, incumbent=_history_config(incumbent),
            )
        except Exception as exc:
            self._failed("read", exc)
            return set()

    def fresh(self, candidate: dict[str, Any], rejected: set[str]) -> bool:
        if not rejected:
            return True
        try:
            from .improvement_history import digest

            return digest(_history_config(candidate)) not in rejected
        except Exception as exc:
            self._failed("digest", exc)
            return True

    def record(self, incumbent: dict[str, Any], candidate: dict[str, Any],
               incumbent_result: BenchResult, candidate_result: BenchResult | None,
               improved: bool, *, kind: str = "mutation", rejection: str | None = None) -> None:
        if self._history is None:
            return
        try:
            self._history.record(
                scope=self.scope,
                incumbent=_history_config(incumbent),
                candidate=_history_config(candidate),
                incumbent_metrics=_history_metrics(incumbent_result),
                candidate_metrics=(None if candidate_result is None
                                   else _history_metrics(candidate_result)),
                decision=("evaluation_error" if candidate_result is None else
                          "improved" if improved else "rejected"),
                reason=(rejection or "benchmark_evaluation_error" if candidate_result is None else
                        "benchmark_gate_passed" if improved else rejection or "benchmark_gate_rejected"),
                prediction=None,
                kind=kind,
            )
        except Exception as exc:
            self._failed("record", exc)


# ══════════════════════════════════════════════════════════════════════
# Cautious Parameter Updates — Momentum-Dampened Autotune
# ══════════════════════════════════════════════════════════════════════
#
# Instead of binary keep/discard, three mechanisms:
#
# 1. EMA Blending: Instead of full replacement, blend the winning
#    config with the current best:
#      p_new = (1 - α) · p_old + α · p_candidate
#    where α scales with improvement magnitude (big improvement = faster adoption).
#
# 2. Polyak Averaging: Maintain a running average of all kept configs.
#    After tuning completes, the Polyak average is often more robust
#    than the single best (Polyak & Juditsky, 1992).
#
# 3. Config Drift Penalty: The composite score penalises configs that
#    stray too far from defaults, preventing the autotuner from finding
#    adversarial parameter regions that overfit the benchmark.
# ══════════════════════════════════════════════════════════════════════

def _ema_blend(best: dict[str, Any], candidate: dict[str, Any],
               alpha: float) -> dict[str, Any]:
    """EMA blend: p = (1-α)·best + α·candidate for numeric params.

    A parameter the candidate introduces is blended from the midpoint of its
    range, not dropped.

    Requiring `key in best` made a mutation that introduces a parameter the
    incumbent lacks permanently unadoptable: the blend dropped the new key, so
    `blended` collapsed to exactly `best_config`, re-scored identically, and the
    acceptance gate discarded it. `_default_runtime_config()` ships only the
    four weights, so `decay_half_life_turns`, `min_relevance_threshold` and
    `exploration_rate` could never enter a runtime config at all -- three of the
    seven tunable parameters were structurally unreachable on a fresh install,
    and the log line gave no hint why. Observed in a 12-iteration native run at
    iterations 4, 5, 9 and 12.

    The midpoint is the same prior `mutate_config` uses when it introduces a
    parameter, so a first appearance blends toward the value the mutation
    proposed rather than toward an arbitrary edge of the range.
    """
    blended = dict(best)
    for key in TUNABLE_PARAMS:
        if key not in candidate:
            continue
        lo, hi = TUNABLE_PARAMS[key]
        old_val = float(best[key]) if key in best else (float(lo) + float(hi)) / 2
        new_val = float(candidate[key])
        val = (1 - alpha) * old_val + alpha * new_val
        val = max(float(lo), min(float(hi), val))
        if isinstance(lo, int):
            blended[key] = int(round(val))
        else:
            blended[key] = round(val, 4)
    return blended


def _polyak_update(avg: dict[str, Any], config: dict[str, Any],
                   count: int) -> dict[str, Any]:
    """Polyak running average: avg = ((n-1)·avg + config) / n."""
    updated = dict(avg)
    for key in TUNABLE_PARAMS:
        if key in config and key in avg:
            old_avg = float(avg[key])
            new_val = float(config[key])
            val = (old_avg * (count - 1) + new_val) / count
            lo, hi = TUNABLE_PARAMS[key]
            val = max(float(lo), min(float(hi), val))
            if isinstance(lo, int):
                updated[key] = int(round(val))
            else:
                updated[key] = round(val, 4)
    return updated


def log_result(iteration: int, config: dict[str, Any], result: BenchResult,
               status: str, description: str) -> None:
    """Append to results.tsv (structured experiment log)."""
    header = "iteration\tscore\trecall\tefficiency\tavg_ms\tstatus\tdescription\n"
    if not RESULTS_PATH.exists():
        with open(RESULTS_PATH, "w") as f:
            f.write(header)

    score = composite_score(result)
    with open(RESULTS_PATH, "a") as f:
        f.write(f"{iteration}\t{score:.4f}\t{result.recall_accuracy:.4f}\t"
                f"{result.context_efficiency:.6f}\t{result.avg_wall_time_ms:.1f}\t"
                f"{status}\t{description}\n")


def run_autotune(iterations: int = 100,
                 time_budget: float = DEFAULT_TIME_BUDGET_SECS,
                 bench_only: bool = False,
                 coordinated: bool = False) -> None:
    """
    The experiment loop: mutate → evaluate → keep/discard → repeat.

    LOOP:
      1. Load current config
      2. Mutate one parameter
      3. Evaluate on benchmark suite
      4. If score improved → keep (advance)
      5. If score equal or worse → discard (revert)
      6. Log results
      7. Repeat
    """
    config_path = runtime_config_path()
    cases = load_cases()
    if not cases:
        _log("Entroly Autotune -- no benchmark cases found (pip-install mode), skipping")
        return
    config = load_config(config_path)

    _log(f"Entroly Autotune -- {len(cases)} benchmark cases loaded")
    _log(f"Time budget per case: {time_budget}s")

    _log("\n--- Baseline evaluation ---")
    baseline = evaluate(
        config,
        cases,
        time_budget,
        benchmark_seed=AUTOTUNE_BENCHMARK_SEED,
    )
    invalid_baseline = _benchmark_rejection(baseline, baseline, cases)
    if invalid_baseline is not None:
        raise RuntimeError(f"autotune baseline failed: {invalid_baseline}")
    baseline_score = composite_score(baseline)
    _log(f"Baseline score: {baseline_score:.4f} "
         f"(recall={baseline.recall_accuracy:.3f}, "
         f"efficiency={baseline.context_efficiency:.6f}, "
         f"avg_ms={baseline.avg_wall_time_ms:.1f})")
    log_result(0, config, baseline, "keep", "baseline")

    if bench_only:
        _log("\nPer-case breakdown:")
        for pc in baseline.per_case:
            _log(f"  {pc['case_id']}: recall={pc.get('recall', 0):.2f}, "
                 f"tokens={pc.get('tokens_used', 0)}, "
                 f"wall_ms={pc.get('wall_ms', 0):.1f}")
        return

    best_score = baseline_score
    best_result = baseline
    best_config = dict(config)
    defaults = dict(config)  # Original config for drift penalty
    improvements = 0

    # Polyak averaging state
    polyak_avg = dict(config)
    polyak_count = 1

    # EMA blending rate: scales with improvement magnitude
    # Base alpha = 0.3 (cautious). Doubles when improvement > 5% of score.
    ema_base_alpha = 0.3

    history = _BenchmarkHistory(
        config_path, cases, "composite_drift.v1", time_budget, defaults,
    )

    # Records are held until the realized outcome is known.
    #
    # Recording `improved` against `best_score` at evaluation time described the
    # wrong event. A mutation can beat the incumbent and then have its EMA blend
    # fail the gate, which discards the trial -- but the mutation was already
    # written as `decision="improved", reason="benchmark_gate_passed"` while
    # `results.tsv` and the saved config both said discard. Two consequences:
    # `entroly learning-history` could not distinguish "won" from "beat the
    # incumbent then collapsed", and the fingerprint never entered the rejected
    # set, so the loop could re-propose that exact mutation indefinitely at two
    # full benchmark evaluations per attempt. That is the one case the avoidance
    # feature exists to prevent.
    pending: list[dict[str, Any]] = []

    def evaluate_proposal(candidate: dict[str, Any], kind: str) -> tuple[BenchResult, float]:
        try:
            result = evaluate(
                candidate, cases, time_budget,
                benchmark_seed=AUTOTUNE_BENCHMARK_SEED,
            )
        except Exception:
            # Evaluation failed, so there is no outcome to wait for.
            history.record(best_config, candidate, best_result, None, False, kind=kind)
            raise
        rejection = _benchmark_rejection(result, best_result, cases)
        score = composite_score(result, candidate, defaults) if rejection is None else float("-inf")
        if kind == "polyak_average":
            improved = score >= best_score
        else:
            improved = score > best_score or (
                score == best_score and result.avg_wall_time_ms < best_result.avg_wall_time_ms
            )
        observed = None if rejection == "invalid_benchmark_measurement" else result
        pending.append({
            "incumbent": best_config, "candidate": candidate,
            "incumbent_result": best_result, "observed": observed,
            "improved": improved, "kind": kind, "rejection": rejection,
        })
        return result, score

    def flush_pending(kept: bool) -> None:
        """Write held records against the trial's realized outcome.

        A proposal rejected by the benchmark gate keeps its own rejection -- that
        is a fact about the proposal, not about the trial. Everything else is
        recorded as improved only if the trial actually kept a configuration, so
        a discarded trial always lands in the rejected set.
        """
        for row in pending:
            improved = row["improved"] if row["rejection"] else (row["improved"] and kept)
            history.record(row["incumbent"], row["candidate"], row["incumbent_result"],
                           row["observed"], improved,
                           kind=row["kind"], rejection=row["rejection"])
        pending.clear()

    _log(f"\n--- Starting {iterations} experiments (cautious updates) ---")
    _log("(EMA blending + Polyak averaging + drift penalty)\n")

    discard_streak = 0
    for i in range(1, iterations + 1):
        # After three discarded trials, spend the next trial on a coordinated
        # proposal. It consumes the same iteration slot and uses the same gate.
        joint = coordinated and discard_streak >= 3
        rejected = history.rejected(best_config)
        candidate = mutate_config(best_config, parameters=2) if joint else mutate_config(best_config)
        # History only changes proposal order. With no fresh proposal after
        # eight bounded retries, validate the original fallback again.
        fallback = candidate
        for _ in range(8):
            if history.fresh(candidate, rejected):
                break
            candidate = mutate_config(best_config, parameters=2) if joint else mutate_config(best_config)
        if not history.fresh(candidate, rejected):
            candidate = fallback
        mutated_param = candidate.pop("_mutated_param", "unknown")
        changed_params = mutated_param.split(",")
        old_values = {name: best_config.get(name) for name in changed_params}

        result, score = evaluate_proposal(candidate, "joint_mutation" if joint else "mutation")

        if score > best_score:
            # ── Cautious update: EMA blend instead of full replacement ──
            # Alpha scales with improvement magnitude: big jumps get faster
            # adoption, small improvements get cautious blending.
            delta_pct = (score - best_score) / max(best_score, 0.001)
            alpha = min(1.0, ema_base_alpha * (1.0 + delta_pct * 10.0))

        elif (score == best_score and
              result.avg_wall_time_ms < best_result.avg_wall_time_ms):
            alpha = ema_base_alpha * 0.5
        else:
            alpha = None

        if alpha is not None:
            blended = _ema_blend(best_config, candidate, alpha)
            if blended != candidate:
                result, score = evaluate_proposal(blended, "ema_blend")
            candidate = blended

        keep = (score > best_score or
                (score == best_score and
                 result.avg_wall_time_ms < best_result.avg_wall_time_ms))
        # Flushed before anything is persisted, and before `best_*` move: the
        # held records name the *previous* incumbent, and a config must never
        # reach disk without its record already written.
        flush_pending(keep)

        if keep:
            status = "keep"
            if score > best_score:
                improvements += 1
                polyak_count += 1
                polyak_avg = _polyak_update(polyak_avg, candidate, polyak_count)
                marker = f">>> a={alpha:.2f}"
            else:
                marker = "  ="
            best_score = score
            best_result = result
            best_config = candidate
            save_config(best_config, config_path)
        else:
            status = "discard"
            marker = "   "

        discard_streak = 0 if status == "keep" or joint else discard_streak + 1
        if len(changed_params) == 1:
            description = f"{mutated_param}: {old_values[mutated_param]} -> {candidate.get(mutated_param)}"
        else:
            new_values = {name: candidate.get(name) for name in changed_params}
            description = f"{mutated_param}: {old_values} -> {new_values}"
        log_result(i, candidate, result, status, description)

        _log(f"{marker} [{i:04d}] score={score:.4f} "
             f"(recall={result.recall_accuracy:.3f}, "
             f"eff={result.context_efficiency:.6f}) "
             f"| {status:7s} | {description}")

    # ── Final: evaluate Polyak average ──
    if polyak_count > 2:
        _log(f"\n--- Evaluating Polyak average ({polyak_count} samples) ---")
        polyak_result, polyak_score = evaluate_proposal(polyak_avg, "polyak_average")
        _log(f"Polyak score: {polyak_score:.4f} vs best: {best_score:.4f}")

        if polyak_score >= best_score:
            _log("  -> Polyak average is at least as good -- using it")
            flush_pending(True)
            best_config = polyak_avg
            best_score = polyak_score
            best_result = polyak_result
        else:
            _log("  -> Best single config is better -- keeping it")
            flush_pending(False)

    _log("\n--- Summary ---")
    _log(f"Total experiments: {iterations}")
    _log(f"Improvements found: {improvements}")
    _log(f"Baseline score: {baseline_score:.4f}")
    _log(f"Best score: {best_score:.4f}")
    delta_final = ((best_score - baseline_score) / max(baseline_score, 0.001)) * 100
    _log(f"Improvement: {delta_final:.1f}%")
    _log(f"Polyak samples: {polyak_count}")
    _log(f"\nBest config saved to {config_path}")
    _log(f"Full results log: {RESULTS_PATH}")

    save_config(best_config, config_path)


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Entroly autonomous self-tuning loop")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--time-budget", type=float,
                        default=DEFAULT_TIME_BUDGET_SECS)
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument(
        "--coordinated", action="store_true",
        help="Try a two-parameter proposal after three discarded trials (experimental)",
    )
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    run_autotune(
        iterations=args.iterations,
        time_budget=args.time_budget,
        bench_only=args.bench_only,
        coordinated=args.coordinated,
    )


if __name__ == "__main__":
    main()


# ═══════════════════════════════════════════════════════════════════════════
# COMPONENT FEEDBACK BUS — Universal Self-Improvement Signal
# ═══════════════════════════════════════════════════════════════════════════
#
# Every component in Entroly should self-improve. The ComponentFeedbackBus
# provides a single, lightweight mechanism for this:
#
#   1. Any component can log(component, metric, value) after each operation
#   2. The bus persists episodes to component_feedback.jsonl
#   3. Components query their own history and tune their parameters
#
# The key insight (and what makes this revolutionary): this is a
# GRADIENT-FREE stochastic optimization framework. Each component
# maintains an exponential moving average (EMA) of its own metric,
# and adjusts its parameter in the direction that improves the EMA.
#
# No provider or LLM calls. Pure local O(1) computation per episode; local
# compute and persistence still apply.
#
# Mathematical formulation:
#   θ_{t+1} = θ_t + α · sign(EMA_recent - EMA_baseline) · step_size
#   where α = learning_rate, EMA = exponential moving average of metric
#
# This is equivalent to online stochastic gradient approximation (SPSA)
# but with zero function evaluations — observations come from real usage.

class ComponentFeedbackBus:
    """Universal feedback bus for all Entroly components.

    Allows any component to log metrics and self-tune parameters
    based on observed outcomes without provider calls. All work is local.
    """

    # EMA smooth factor: higher = more responsive to recent data
    EMA_ALPHA = 0.15

    def __init__(self, data_dir: str):
        self._data_dir = Path(data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._path = self._data_dir / "component_feedback.jsonl"
        self._emas: dict[str, dict[str, float]] = {}
        self._counts: dict[str, int] = {}

    def log(
        self,
        component: str,
        metric: str,
        value: float,
        params: dict[str, float] | None = None,
    ) -> None:
        """Log a metric observation for a component.

        Args:
            component: Component name (e.g., 'epistemic_router', 'prefetch')
            metric: Metric name (e.g., 'hit_rate', 'success_rate')
            value: Observed value (float)
            params: Current parameter snapshot (for correlation analysis)
        """
        entry = {
            "t": time.time(),
            "c": component,
            "m": metric,
            "v": value,
        }
        if params:
            entry["p"] = params

        try:
            with open(self._path, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception:
            pass

        # Update in-memory EMA
        key = f"{component}:{metric}"
        if key not in self._emas:
            self._emas[key] = {"ema": value, "baseline": value}
            self._counts[key] = 1
        else:
            self._counts[key] += 1
            ema = self._emas[key]
            ema["ema"] = self.EMA_ALPHA * value + (1 - self.EMA_ALPHA) * ema["ema"]
            # Update baseline every 20 episodes (slow-moving reference)
            if self._counts[key] % 20 == 0:
                ema["baseline"] = ema["ema"]

    def get_trend(self, component: str, metric: str) -> dict[str, Any]:
        """Get the current trend for a component's metric.

        Returns:
            {ema, baseline, improving, delta, count}
        """
        key = f"{component}:{metric}"
        if key not in self._emas:
            return {"ema": 0.0, "baseline": 0.0, "improving": False, "delta": 0.0, "count": 0}

        ema = self._emas[key]
        delta = ema["ema"] - ema["baseline"]
        return {
            "ema": round(ema["ema"], 6),
            "baseline": round(ema["baseline"], 6),
            "improving": delta > 0,
            "delta": round(delta, 6),
            "count": self._counts[key],
        }

    def suggest_adjustment(
        self,
        component: str,
        metric: str,
        current_value: float,
        bounds: tuple[float, float],
        step_size: float = 0.01,
        maximize: bool = True,
    ) -> float:
        """Suggest a parameter adjustment based on observed metric trend.

        Uses SPSA-inspired gradient-free optimization:
        If metric is improving → keep direction
        If metric is degrading → reverse direction

        Args:
            component: Component name
            metric: Metric to optimize
            current_value: Current parameter value
            bounds: (min, max) bounds for the parameter
            step_size: How much to adjust per step
            maximize: True if higher metric is better

        Returns:
            Suggested new value for the parameter
        """
        trend = self.get_trend(component, metric)
        if trend["count"] < 5:
            return current_value  # Not enough data

        delta = trend["delta"]
        direction = 1.0 if (delta > 0) == maximize else -1.0
        new_value = current_value + direction * step_size * (bounds[1] - bounds[0])
        return max(bounds[0], min(bounds[1], new_value))

    def stats(self) -> dict[str, Any]:
        """Return all component feedbacks at a glance."""
        result = {}
        for key, ema in self._emas.items():
            delta = ema["ema"] - ema["baseline"]
            result[key] = {
                "ema": round(ema["ema"], 4),
                "baseline": round(ema["baseline"], 4),
                "improving": delta > 0,
                "episodes": self._counts.get(key, 0),
            }
        return result


# ═══════════════════════════════════════════════════════════════════════════
# CROSS-SESSION FEEDBACK JOURNAL + REWARD-WEIGHTED OPTIMIZATION
# ═══════════════════════════════════════════════════════════════════════════
#
# These classes add the same capabilities as the JS autotune:
#   1. FeedbackJournal: persistent .jsonl log of (weights, reward) episodes
#   2. reward_weighted_optimize(): closed-form optimal weights from feedback
#   3. TaskProfileOptimizer: per-task-type weight profiles
#
# The existing bench-based autotune above is untouched. These are additive.
# ═══════════════════════════════════════════════════════════════════════════

WEIGHT_KEYS = ["w_r", "w_f", "w_s", "w_e"]
DECAY_GAMMA = 0.995
WARMUP_EPISODES = 8
MAX_BLEND_RATE = 0.5
MIN_WEIGHT = 0.05
MAX_WEIGHT = 0.80
JOURNAL_MAX_AGE_S = 14 * 24 * 60 * 60  # 14 days



_DOMAIN_DAEMON_LOCK = threading.RLock()
_DOMAIN_DAEMONS: dict[str, threading.Thread] = {}


def start_domain_autotune_daemon(
    name: str,
    tick: Any,
    *,
    interval_s: float = 30.0,
) -> threading.Thread:
    """Run a bounded domain tuner under Entroly's autotune daemon model.

    Domain tuners share daemon lifecycle/priority semantics but own independent
    optimizer state.  Starting the same domain twice is idempotent.
    """
    domain = str(name or "").strip()
    if not domain:
        raise ValueError("autotune domain name is required")
    if not callable(tick):
        raise TypeError("autotune domain tick must be callable")
    interval = max(5.0, min(float(interval_s), 3600.0))

    with _DOMAIN_DAEMON_LOCK:
        existing = _DOMAIN_DAEMONS.get(domain)
        if existing is not None and existing.is_alive():
            return existing

        def _loop() -> None:
            try:
                os.nice(10)
            except (AttributeError, OSError):
                pass
            while True:
                try:
                    tick()
                except Exception:
                    logger.exception("Autotune domain %s tick failed", domain)
                time.sleep(interval)

        thread = threading.Thread(
            target=_loop,
            name=f"entroly-autotune-{domain}",
            daemon=True,
        )
        _DOMAIN_DAEMONS[domain] = thread
        thread.start()
        logger.info(
            "Autotune domain daemon started: %s (interval=%.1fs)",
            domain,
            interval,
        )
        return thread


class FeedbackJournal:
    """Persistent cross-session feedback journal (.jsonl)."""

    def __init__(self, journal_dir: str):
        self.journal_dir = Path(journal_dir)
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        self.journal_path = self.journal_dir / "feedback_journal.jsonl"
        self._cache: list | None = None
        self._lock = threading.RLock()
        self._improvement_history_directories: set[Path] = set()

    def log(self, *, weights: dict[str, float], reward: float,
            selected_count: int = 0, query: str = "",
            selected_sources: list[str] | None = None,
            token_budget: int = 0, turn: int = 0) -> bool:
        """Log a feedback episode."""
        entry = {
            "t": time.time(),
            "w": weights,
            "n": selected_count,
            "src": (selected_sources or [])[:15],
            "q": query[:120],
            "r": max(-1.0, min(1.0, reward)),
            "turn": turn,
            "bgt": token_budget,
        }
        with self._lock:
            try:
                with open(self.journal_path, "a") as f:
                    f.write(json.dumps(entry) + "\n")
                self._cache = None
                return True
            except Exception:
                return False

    def load(self, max_age: float = JOURNAL_MAX_AGE_S) -> list[dict]:
        """Load episodes filtered by max age."""
        with self._lock:
            if self._cache is not None:
                return self._cache
            cutoff = time.time() - max_age
            episodes = []
            try:
                with open(self.journal_path) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            ep = json.loads(line)
                            if ep and ep.get("t", 0) >= cutoff and ep.get("w"):
                                episodes.append(ep)
                        except Exception:
                            pass
            except FileNotFoundError:
                pass
            self._cache = episodes
            return episodes

    def prune(self, max_age: float = JOURNAL_MAX_AGE_S) -> bool:
        """Atomically remove episodes older than max_age."""
        # History uses the runtime config's directory, which need not be the
        # feedback directory. Keep the existing bool contract on any failure.
        try:
            from .improvement_history import ImprovementHistory

            directories = self._improvement_history_directories | {runtime_config_path().parent}
            for directory in directories:
                try:
                    ImprovementHistory(directory).prune()
                except Exception as exc:
                    logger.warning("improvement history prune failed: %s", type(exc).__name__)
        except Exception as exc:
            logger.warning("improvement history prune unavailable: %s", type(exc).__name__)
        with self._lock:
            self._cache = None
            kept = self.load(max_age)
            self._cache = None
            temp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    "w",
                    dir=self.journal_dir,
                    prefix=f".{self.journal_path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as f:
                    temp_path = Path(f.name)
                    for ep in kept:
                        f.write(json.dumps(ep) + "\n")
                temp_path.replace(self.journal_path)
                return True
            except Exception:
                if temp_path is not None:
                    try:
                        temp_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                return False

    def count(self) -> int:
        return len(self.load())

    def stats(self) -> dict[str, Any]:
        eps = self.load()
        if not eps:
            return {
                "episodes": 0,
                "successes": 0,
                "failures": 0,
                "avg_reward": 0,
                "last_episode_at": None,
                "last_reward": None,
            }
        successes = sum(1 for e in eps if e["r"] > 0)
        failures = sum(1 for e in eps if e["r"] < 0)
        avg_reward = sum(e["r"] for e in eps) / len(eps)
        # The journal is append-only and `load()` preserves file order, so
        # "last" means the most recently appended valid episode. Using max(t)
        # is unstable when several writes occur inside the same clock tick.
        last_ep = eps[-1]
        return {
            "episodes": len(eps),
            "successes": successes,
            "failures": failures,
            "avg_reward": round(avg_reward, 3),
            "last_episode_at": last_ep.get("t"),
            "last_reward": round(float(last_ep.get("r", 0) or 0), 3),
        }


def _normalize_weights(w: dict[str, float]) -> dict[str, float]:
    """Clamp and normalize weights to sum=1."""
    out = {k: max(MIN_WEIGHT, min(MAX_WEIGHT, w.get(k, 0.25))) for k in WEIGHT_KEYS}
    s = sum(out.values())
    return {k: round(v / s, 4) for k, v in out.items()} if s > 0 else out


def _extract_weights(w: dict) -> dict[str, float]:
    return {
        "w_r": w.get("w_r", w.get("R", 0.30)),
        "w_f": w.get("w_f", w.get("F", 0.25)),
        "w_s": w.get("w_s", w.get("S", 0.25)),
        "w_e": w.get("w_e", w.get("E", 0.20)),
    }


def reward_weighted_optimize(
    episodes: list[dict],
    current_weights: dict[str, float],
    *,
    drift_aware: bool = False,
) -> dict[str, Any] | None:
    """
    Reward-weighted regression with:
    - Global advantage normalization (REINFORCE++, 2025)
    - Exponential decay (EXP3.S non-stationarity) or SOCP drift-aware weights (arXiv:2610.07162)
    - Per-dimension adaptive step (CMA-ES LED, 2024)
    - Fisher information natural gradient
    - Polyak-Ruppert averaging
    """
    if not drift_aware:
        try:
            from entroly_core import py_reward_weighted_optimize  # type: ignore

            result_json = py_reward_weighted_optimize(
                json.dumps(episodes),
                json.dumps(current_weights),
            )
            if result_json:
                return json.loads(result_json)
            return None
        except Exception:
            pass

    if len(episodes) < 3:
        return None

    sorted_eps = sorted(episodes, key=lambda e: e.get("t", 0))
    rewards = [float(e["r"]) for e in sorted_eps]
    if drift_aware:
        from .verified_meta_optimizer import (
            compute_drift_aware_weights,
            estimate_episode_drift_rate,
        )

        rho_hat = estimate_episode_drift_rate(rewards)
        cert_w = compute_drift_aware_weights(len(sorted_eps), rho_hat)
        decay_weights = list(cert_w.weights)
        mu = sum(w * r for w, r in zip(decay_weights, rewards))
        sigma = math.sqrt(sum(w * ((r - mu) ** 2) for w, r in zip(decay_weights, rewards)))
    else:
        mu = sum(rewards) / len(rewards)
        sigma = math.sqrt(sum((r - mu) ** 2 for r in rewards) / len(rewards))
        decay_weights = [DECAY_GAMMA ** (len(sorted_eps) - 1 - i) for i in range(len(sorted_eps))]

    # Edge case: all rewards identical → use raw reward signs
    if sigma < 1e-6:
        advantages = [1.0 if r > 0 else (-1.0 if r < 0 else 0.0) for r in rewards]
    else:
        advantages = [(r - mu) / (sigma + 1e-8) for r in rewards]

    attract = {k: 0.0 for k in WEIGHT_KEYS}
    attract_sum = 0.0
    repel = {k: 0.0 for k in WEIGHT_KEYS}
    repel_sum = 0.0

    for i, ep in enumerate(sorted_eps):
        w = _extract_weights(ep["w"])
        adv = advantages[i]
        decay = decay_weights[i]

        if adv > 0:
            weight = decay * adv
            for k in WEIGHT_KEYS:
                attract[k] += weight * w[k]
            attract_sum += weight
        elif adv < 0:
            weight = decay * abs(adv)
            for k in WEIGHT_KEYS:
                repel[k] += weight * w[k]
            repel_sum += weight

    if attract_sum <= 0:
        return None

    for k in WEIGHT_KEYS:
        attract[k] /= attract_sum
    if repel_sum > 0:
        for k in WEIGHT_KEYS:
            repel[k] /= repel_sum

    # Per-dimension stats
    dim_stats = {}
    for k in WEIGHT_KEYS:
        values = [_extract_weights(e["w"])[k] for e in sorted_eps]
        mean = sum(values) / len(values)
        std = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values)) or 0.01
        snr = abs(attract[k] - current_weights[k]) / std
        dim_stats[k] = {"mean": mean, "std": std, "snr": snr}

    N = len(episodes)
    confidence = min(1.0, N / WARMUP_EPISODES)
    base_alpha = confidence * MAX_BLEND_RATE

    beta = 0.15 * min(1.0, repel_sum / attract_sum) if repel_sum > 0 else 0
    optimal = {}
    blended = {}

    for k in WEIGHT_KEYS:
        repel_delta = (repel[k] - current_weights[k]) if repel_sum > 0 else 0
        optimal[k] = attract[k] - beta * repel_delta

        nat_grad_scale = 1.0 / (dim_stats[k]["std"] ** 2 + 0.01)
        sigmoid_snr = 1.0 / (1.0 + math.exp(-2 * (dim_stats[k]["snr"] - 0.5)))
        alpha_k = base_alpha * sigmoid_snr

        direction = (optimal[k] - current_weights[k]) * nat_grad_scale
        clamped = max(-0.1, min(0.1, direction))
        blended[k] = current_weights[k] + alpha_k * clamped

    # Polyak average
    polyak = {k: 0.0 for k in WEIGHT_KEYS}
    for ep in sorted_eps:
        w = _extract_weights(ep["w"])
        for k in WEIGHT_KEYS:
            polyak[k] += w[k]
    for k in WEIGHT_KEYS:
        polyak[k] /= len(sorted_eps)

    # Regret
    avg_positive = (
        sum(e["r"] for e in episodes if e["r"] > 0) /
        max(sum(1 for e in episodes if e["r"] > 0), 1)
    )
    estimated_regret = max(0, (avg_positive - mu) * N)

    return {
        "optimal": _normalize_weights(optimal),
        "blended": _normalize_weights(blended),
        "polyak": _normalize_weights(polyak),
        "confidence": confidence,
        "success_count": sum(1 for e in episodes if e["r"] > 0),
        "failure_count": sum(1 for e in episodes if e["r"] < 0),
        "total_episodes": N,
        "estimated_regret": round(estimated_regret, 2),
    }


# ═══════════════════════════════════════════════════════════════════════════
# TASK-CONDITIONED WEIGHT PROFILES (Novel)
# ═══════════════════════════════════════════════════════════════════════════

TASK_PATTERNS = {
    "Debugging":     re.compile(r"\b(fix|bug|error|crash|issue|debug|broken|fail|wrong|exception)\b", re.I),
    "Feature":       re.compile(r"\b(add|implement|create|build|feature|new|support|integrate|enable)\b", re.I),
    "Refactoring":   re.compile(r"\b(refactor|clean|reorganize|simplify|extract|rename|move|split|merge)\b", re.I),
    "Performance":   re.compile(r"\b(optimize|performance|slow|fast|speed|cache|memory|leak|bottleneck)\b", re.I),
    "Testing":       re.compile(r"\b(test|spec|assert|expect|mock|stub|coverage|unit|integration|e2e)\b", re.I),
    "Documentation": re.compile(r"\b(document|readme|comment|explain|describe|usage|api)\b", re.I),
}

TASK_PRIORS = {
    "Debugging":     {"w_r": 0.35, "w_f": 0.15, "w_s": 0.35, "w_e": 0.15},
    "Feature":       {"w_r": 0.20, "w_f": 0.25, "w_s": 0.25, "w_e": 0.30},
    "Refactoring":   {"w_r": 0.15, "w_f": 0.35, "w_s": 0.20, "w_e": 0.30},
    "Performance":   {"w_r": 0.25, "w_f": 0.30, "w_s": 0.25, "w_e": 0.20},
    "Testing":       {"w_r": 0.30, "w_f": 0.20, "w_s": 0.30, "w_e": 0.20},
    "Documentation": {"w_r": 0.20, "w_f": 0.20, "w_s": 0.30, "w_e": 0.30},
    "General":       {"w_r": 0.30, "w_f": 0.25, "w_s": 0.25, "w_e": 0.20},
}


def classify_query(query: str) -> str:
    """Classify a query into a task type."""
    try:
        from entroly_core import py_classify_learning_query  # type: ignore

        return py_classify_learning_query(query)
    except Exception:
        pass

    if not query:
        return "General"
    for task_type, pattern in TASK_PATTERNS.items():
        if pattern.search(query):
            return task_type
    return "General"


class TaskProfileOptimizer:
    """Per-task-type weight optimization from feedback journal."""

    def __init__(self, journal: FeedbackJournal):
        self.journal = journal
        self._profiles: dict[str, dict] = {}

    def optimize_all(self) -> dict[str, dict]:
        """Classify episodes by task type and optimize each independently."""
        episodes = self.journal.load()
        if len(episodes) < 3:
            return {}

        try:
            from entroly_core import py_optimize_task_profiles  # type: ignore

            profiles = json.loads(py_optimize_task_profiles(json.dumps(episodes)))
            if isinstance(profiles, dict):
                self._profiles = profiles
                return profiles
        except Exception:
            pass

        buckets: dict[str, list] = {}
        for ep in episodes:
            task_type = classify_query(ep.get("q", ""))
            buckets.setdefault(task_type, []).append(ep)

        profiles = {}
        for task_type, task_eps in buckets.items():
            prior = TASK_PRIORS.get(task_type, TASK_PRIORS["General"])
            if len(task_eps) >= 3:
                result = reward_weighted_optimize(task_eps, prior)
                if result:
                    profiles[task_type] = {
                        "weights": result["blended"],
                        "confidence": result["confidence"],
                        "episodes": len(task_eps),
                    }
            if task_type not in profiles:
                profiles[task_type] = {
                    "weights": dict(prior),
                    "confidence": 0,
                    "episodes": len(task_eps),
                }

        # Add unseen task types with priors
        for task_type, prior in TASK_PRIORS.items():
            if task_type not in profiles:
                profiles[task_type] = {"weights": dict(prior), "confidence": 0, "episodes": 0}

        self._profiles = profiles
        return profiles

    def get_profile_for_query(self, query: str) -> tuple[dict[str, float], str, float]:
        """Get optimal weights for a query. Returns (weights, task_type, confidence)."""
        task_type = classify_query(query)
        profile = self._profiles.get(task_type)
        if profile and profile["confidence"] > 0:
            return profile["weights"], task_type, profile["confidence"]
        prior = TASK_PRIORS.get(task_type, TASK_PRIORS["General"])
        return prior, task_type, 0.0

    def apply_to_engine(self, engine, query: str) -> tuple[str, float]:
        """Apply task-conditioned weights to an engine."""
        weights, task_type, confidence = self.get_profile_for_query(query)
        if hasattr(engine, "_use_rust") and engine._use_rust:
            engine._rust.set_weights(
                weights["w_r"], weights["w_f"], weights["w_s"], weights["w_e"]
            )
        elif hasattr(engine, "set_weights"):
            engine.set_weights(
                weights["w_r"], weights["w_f"], weights["w_s"], weights["w_e"]
            )
        return task_type, confidence


# ═══════════════════════════════════════════════════════════════════════════
# DREAMING LOOP — Autonomous Self-Play Optimization (Pillar 3)
# ═══════════════════════════════════════════════════════════════════════════
#
# During idle cycles (no user queries for >60s), the system "dreams":
# it generates counterfactual queries from its own experience
# (FeedbackJournal), tests weight configurations against the real benchmark
# harness, and keeps only configurations that improve context_efficiency.
# When a VerifiedDreamController is supplied, a world model can rank which
# mutations to test next. Model predictions remain proposal-only; the real
# benchmark still decides whether a configuration is promoted.
#
# Mathematical foundation:
#   The dreaming loop solves the rate-distortion dual:
#     D*(R) = min_{W} E_q~P_synth[L(q, W)]   s.t.  R(W) ≤ budget
#   where W are PRISM weights, L is the loss (1 - context_efficiency),
#   q is drawn from the synthetic query distribution P_synth, and
#   R(W) is the token cost of the resulting context.
#
#   P_synth is constructed to maximize coverage of the joint
#   (task_type × entity × budget) space observed in the journal,
#   ensuring the system explores corners of its experience it rarely
#   encounters in real traffic.
#
# Operational invariants:
#   - Zero tokens: all computation is local (CPU-only)
#   - Real-gated promotion: only benchmarked configs can replace the baseline
#   - Evidence separation: model-generated transitions never train as reality
#   - Bounded resource usage: max N iterations per dream cycle (default 10)
#   - Non-blocking: runs in a background thread, yields to user queries

DREAMING_IDLE_THRESHOLD_S = 60.0    # seconds of inactivity before dreaming
DREAMING_MAX_ITERATIONS = 10        # max experiments per dream cycle
DREAMING_WEIGHT_PERTURB_STD = 0.05  # standard deviation for weight perturbation
DREAMING_CANDIDATE_POOL = 8         # candidates ranked per real experiment
DREAMING_METRIC_TOLERANCE = 1e-12   # numerical tolerance for Pareto gates
# Cooldown between dream cycles to avoid continuous dreaming while idle.
DREAMING_COOLDOWN_S = 5 * 60.0      # seconds


class DreamingLoop:
    """Autonomous self-play optimization during idle cycles.

    Generates proposal scenarios from the FeedbackJournal, uses them to
    diversify bounded perturbations, and keeps only real-benchmark gains.
    All computation is local and makes no provider call; local compute applies.
    """

    def __init__(
        self,
        journal: FeedbackJournal,
        config_path: Path | None = None,
        max_iterations: int = DREAMING_MAX_ITERATIONS,
        cooldown_s: float = DREAMING_COOLDOWN_S,
        archetype_optimizer: Any = None,
        engine: Any = None,
        world_model_controller: Any = None,
    ):
        self._journal = journal
        self._config_path = config_path or runtime_config_path()
        if isinstance(journal, FeedbackJournal):
            journal._improvement_history_directories.add(Path(self._config_path).parent)
        self._history: _BenchmarkHistory | None = None
        self._max_iterations = max_iterations
        self._cooldown_s = cooldown_s
        self._last_activity: float = time.time()
        self._last_check_at: float | None = None
        self._total_dreams: int = 0
        self._total_improvements: int = 0
        self._best_efficiency: float = 0.0
        self._archetype_optimizer = archetype_optimizer
        # Optional reference to the live EntrolyEngine. When set, every
        # improvement that touches w_resonance is also pushed to the engine
        # via set_w_resonance(), so the Rust 5D PRISM optimizer learns from
        # the same prior as the Python archetype profile. Without this, the
        # Rust optimizer cold-starts at 0 and ignores Python priors.
        self._engine = engine
        self._world_model_controller = world_model_controller
        self._world_model_guided_experiments = 0
        self._world_model_real_transitions = 0
        self._world_model_dream_proposals = 0
        self._last_world_model_error: str | None = None
        self._last_dream_result: dict[str, Any] | None = None
        self._last_dream_at: float | None = None
        self._dream_in_progress: bool = False

    def record_activity(self) -> None:
        """Called on every user query to reset the idle timer."""
        self._last_activity = time.time()

    def should_dream(self) -> bool:
        """Returns True if the system has been idle long enough to dream."""
        now = time.time()
        idle_ok = (now - self._last_activity) > DREAMING_IDLE_THRESHOLD_S
        if not idle_ok:
            return False
        if self._last_dream_at is None:
            return True
        return (now - self._last_dream_at) >= self._cooldown_s

    def generate_experiment_scenarios(self) -> list[dict[str, Any]]:
        """Generate proposal-only experiment scenarios from journal history.

        Constructs a set of counterfactual queries that maximizes
        coverage of the (task_type × entity) space. Each query
        combines an entity from past episodes with a task pattern
        from TASK_PATTERNS, generating situations the system may
        not have encountered in real traffic.

        This is proposal diversity, not generated training data. Scenario
        content may influence which mutation is tried, but only the fixed
        benchmark supplies real evidence or permits promotion.
        """
        episodes = self._journal.load()
        if not episodes:
            # No history — generate from TASK_PATTERNS alone
            return [
                {"query": f"{task_type.lower()} the main module",
                 "task_type": task_type,
                 "budget": 8000}
                for task_type in TASK_PATTERNS
            ]

        # Extract unique entities and queries from episodes
        seen_entities: set[str] = set()
        seen_queries: list[str] = []
        for ep in episodes:
            q = ep.get("q", "")
            if q:
                seen_queries.append(q)
                # Extract entity-like terms (multi-word or dotted identifiers)
                for term in re.findall(r'[a-zA-Z_][\w.]*', q):
                    if len(term) > 3 and "." in term or len(term) > 6:
                        seen_entities.add(term)

        # Generate counterfactual queries: cross product of
        # (task_type × entity) that we haven't seen in real traffic
        synthetic: list[dict[str, Any]] = []

        # Type 1: Replay successful episodes with perturbed budgets
        for ep in episodes[-5:]:
            if ep.get("r", 0) > 0:
                for budget_mult in [0.5, 0.75, 1.5]:
                    synthetic.append({
                        "query": ep.get("q", ""),
                        "task_type": classify_query(ep.get("q", "")),
                        "budget": int(ep.get("bgt", 8000) * budget_mult),
                        "origin": "replay_budget_perturb",
                    })

        # Type 2: Novel queries combining entities × task patterns
        entity_list = list(seen_entities)[:10]
        task_names = list(TASK_PATTERNS.keys())
        for entity in entity_list:
            task = random.choice(task_names)
            verbs = {
                "Debugging": "fix",
                "Feature": "implement",
                "Refactoring": "refactor",
                "Performance": "optimize",
                "Testing": "test",
                "Documentation": "document",
            }
            verb = verbs.get(task, "explain")
            synthetic.append({
                "query": f"{verb} {entity}",
                "task_type": task,
                "budget": 8000,
                "origin": "cross_product",
            })

        # Type 3: Failure replay — specifically re-test areas that failed
        for ep in episodes:
            if ep.get("r", 0) < 0:
                synthetic.append({
                    "query": ep.get("q", ""),
                    "task_type": classify_query(ep.get("q", "")),
                    "budget": ep.get("bgt", 8000),
                    "origin": "failure_replay",
                })

        # Shuffle and limit
        random.shuffle(synthetic)
        return synthetic[:self._max_iterations * 3]

    def generate_synthetic_queries(self) -> list[dict[str, Any]]:
        """Backward-compatible alias for proposal-only scenarios."""
        return self.generate_experiment_scenarios()

    @staticmethod
    def _config_vector(config: dict[str, Any]) -> tuple[float, ...]:
        """Normalize the tunable config into a stable world-model state."""
        values = []
        for name, (lower, upper) in TUNABLE_PARAMS.items():
            default = (lower + upper) / 2
            value = float(config.get(name, default))
            values.append((value - float(lower)) / max(float(upper - lower), 1e-12))
        return tuple(max(0.0, min(1.0, value)) for value in values)

    @staticmethod
    def _config_policy_version(config: dict[str, Any]) -> str:
        """Bind real evidence to the exact tunable context-policy surface."""
        payload = {
            name: config.get(name)
            for name in sorted(TUNABLE_PARAMS)
            if name in config
        }
        canonical = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        return f"prism-config:{digest}"

    @classmethod
    def _config_action(
        cls,
        current: dict[str, Any],
        candidate: dict[str, Any],
    ) -> tuple[float, ...]:
        before = cls._config_vector(current)
        after = cls._config_vector(candidate)
        return tuple(right - left for left, right in zip(before, after))

    @staticmethod
    def _mutate_dream_config(
        config: dict[str, Any],
        scenario: dict[str, Any] | None = None,
        *,
        candidate_index: int = 0,
    ) -> dict[str, Any]:
        """Create one bounded, scenario-conditioned counterfactual action.

        A stable local RNG binds proposals to task/budget coverage without
        changing benchmark cases or treating imagined text as evidence.
        """
        mutated = dict(config)
        payload = {
            "scenario": scenario or {},
            "config": {
                key: config.get(key)
                for key in sorted(TUNABLE_PARAMS)
                if key in config
            },
            "candidate_index": int(candidate_index),
        }
        seed = int.from_bytes(
            hashlib.sha256(
                json.dumps(
                    payload,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    default=str,
                ).encode("utf-8")
            ).digest()[:8],
            "big",
        )
        rng = random.Random(seed)
        budget = max(1, int((scenario or {}).get("budget", 8_000) or 8_000))
        perturb_scale = max(0.5, min(1.5, budget / 8_000.0))
        for param, (lower, upper) in TUNABLE_PARAMS.items():
            if param not in mutated:
                continue
            current = mutated[param]
            delta = rng.gauss(0, DREAMING_WEIGHT_PERTURB_STD * perturb_scale)
            new_value = max(lower, min(upper, current + delta * (upper - lower)))
            if isinstance(current, int):
                new_value = int(round(new_value))
            mutated[param] = new_value
        return mutated

    def _select_dream_candidate(
        self,
        config: dict[str, Any],
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        controller = self._world_model_controller
        if controller is None or len(candidates) <= 1:
            return candidates[0]
        actions = [self._config_action(config, candidate) for candidate in candidates]
        pool_commitment = hashlib.sha256(
            "|".join(
                self._config_policy_version(candidate) for candidate in candidates
            ).encode("utf-8")
        ).hexdigest()[:16]
        try:
            propose_experiment = getattr(controller, "propose_experiment", None)
            if callable(propose_experiment):
                rollout = propose_experiment(
                    self._config_vector(config),
                    actions,
                    environment="entroly_autotune_fixed_benchmark_v1",
                    policy_version=f"proposal-pool:{pool_commitment}",
                )
                require_positive_return = False
            else:
                rollout = controller.dream(
                    self._config_vector(config),
                    lambda _state: actions,
                    horizon=1,
                    environment="entroly_autotune_fixed_benchmark_v1",
                    policy_version=f"proposal-pool:{pool_commitment}",
                )
                require_positive_return = True
            if not rollout.transitions:
                return candidates[0]
            # A simulator is allowed to override the deterministic fallback
            # only when its uncertainty-penalized return is strictly positive.
            # Picking the "least bad" imagined action would convert model
            # uncertainty into real experiments with negative expected value.
            if (
                require_positive_return
                and rollout.pessimistic_return <= DREAMING_METRIC_TOLERANCE
            ):
                return candidates[0]
            chosen_action = rollout.transitions[0].action
            for candidate, action in zip(candidates, actions):
                if all(
                    abs(left - right) <= 1e-12
                    for left, right in zip(action, chosen_action)
                ):
                    self._world_model_guided_experiments += 1
                    self._world_model_dream_proposals += 1
                    self._last_world_model_error = None
                    return candidate
        except Exception as exc:
            # Fail closed to an ordinary real benchmark experiment. The error
            # remains visible in stats instead of silently changing behavior.
            self._last_world_model_error = str(exc)
            logger.debug("verified world-model proposal skipped: %s", exc)
        return candidates[0]

    def _record_real_benchmark_transition(
        self,
        current_config: dict[str, Any],
        candidate_config: dict[str, Any],
        current_result: BenchResult,
        candidate_result: BenchResult,
    ) -> None:
        controller = self._world_model_controller
        if controller is None:
            return
        try:
            from .ravs.world_model import VerifiedTransition

            if self._is_pareto_improvement(candidate_result, current_result):
                # The world model predicts a bounded, trust-aligned event:
                # whether this action produced a Pareto improvement. Raw
                # composite deltas are typically orders of magnitude smaller
                # than calibrated uncertainty and make the pessimistic gate
                # mathematically incapable of opening.
                reward_delta = 1.0
            elif (
                abs(
                    candidate_result.recall_accuracy
                    - current_result.recall_accuracy
                )
                <= DREAMING_METRIC_TOLERANCE
                and abs(
                    candidate_result.context_efficiency
                    - current_result.context_efficiency
                )
                <= DREAMING_METRIC_TOLERANCE
            ):
                reward_delta = 0.0
            else:
                # Any dominated result is a failed context-policy experiment;
                # in particular, token savings can never purchase lost recall.
                reward_delta = -1.0
            transition = VerifiedTransition(
                state=self._config_vector(current_config),
                action=self._config_action(current_config, candidate_config),
                next_state=self._config_vector(candidate_config),
                reward=reward_delta,
                environment="entroly_autotune_fixed_benchmark_v1",
                source="entroly.autotune.evaluate",
                verifier="fixed_benchmark_execution",
                strength="strong",
                policy_version=self._config_policy_version(candidate_config),
            )
            controller.observe_real(transition)
            self._world_model_real_transitions += 1
            self._last_world_model_error = None
        except Exception as exc:
            self._last_world_model_error = str(exc)
            logger.warning("verified world-model transition was not recorded: %s", exc)

    @staticmethod
    def _is_pareto_improvement(
        candidate: BenchResult,
        incumbent: BenchResult,
    ) -> bool:
        """Require a strict gain without sacrificing recall or efficiency."""
        recall_delta = candidate.recall_accuracy - incumbent.recall_accuracy
        efficiency_delta = (
            candidate.context_efficiency - incumbent.context_efficiency
        )
        recall_noninferior = recall_delta >= -DREAMING_METRIC_TOLERANCE
        efficiency_noninferior = efficiency_delta >= -DREAMING_METRIC_TOLERANCE
        strict_gain = (
            recall_delta > DREAMING_METRIC_TOLERANCE
            or efficiency_delta > DREAMING_METRIC_TOLERANCE
        )
        return recall_noninferior and efficiency_noninferior and strict_gain

    def run_dream_cycle(self) -> dict[str, Any]:
        """Run one dream cycle: generate synthetic queries, test weight
        perturbations, keep improvements.

        Returns stats about the cycle.
        """
        self._last_check_at = time.time()
        if self._dream_in_progress:
            return {"status": "busy"}
        if not self.should_dream():
            now = time.time()
            idle_seconds = now - self._last_activity
            if idle_seconds <= DREAMING_IDLE_THRESHOLD_S:
                result = {
                    "status": "not_idle",
                    "idle_seconds": idle_seconds,
                }
            else:
                # In this branch we're idle, but still within the cooldown window
                # after a prior dream cycle.
                since_last = (now - self._last_dream_at) if self._last_dream_at is not None else 0.0
                cooldown_remaining = max(0.0, self._cooldown_s - since_last)
                result = {
                    "status": "cooldown",
                    "idle_seconds": idle_seconds,
                    "cooldown_remaining_s": cooldown_remaining,
                }
            self._last_dream_result = dict(result)
            return result

        self._dream_in_progress = True
        t_start = time.time()
        self._total_dreams += 1
        self._last_dream_at = t_start
        try:
            # Load current best config
            config = load_config(self._config_path)
            cases = load_cases()
            if not cases:
                result = {"status": "no_cases", "dream_id": self._total_dreams}
                self._last_dream_result = dict(result)
                return result

            # Evaluate baseline
            baseline = evaluate(
                config,
                cases,
                time_budget=DEFAULT_TIME_BUDGET_SECS,
                benchmark_seed=AUTOTUNE_BENCHMARK_SEED,
            )
            invalid_baseline = _benchmark_rejection(baseline, baseline, cases)
            if invalid_baseline is not None:
                result = {"status": "invalid_baseline", "reason": invalid_baseline}
                self._last_dream_result = dict(result)
                return result
            current_result = baseline
            self._best_efficiency = baseline.context_efficiency
            self._history = _BenchmarkHistory(
                Path(self._config_path), cases, "pareto_recall_efficiency.v1",
                DEFAULT_TIME_BUDGET_SECS,
            )

            improvements = 0
            experiments = 0
            evaluation_errors = 0
            experiment_scenarios = self.generate_experiment_scenarios()
            scenarios_evaluated: list[dict[str, Any]] = []

            for scenario_index, scenario in enumerate(
                experiment_scenarios[: self._max_iterations]
            ):
                # Check if user has become active
                if (time.time() - self._last_activity) <= DREAMING_IDLE_THRESHOLD_S:
                    break

                experiments += 1
                scenarios_evaluated.append({
                    "index": scenario_index,
                    "origin": str(scenario.get("origin", "pattern_only"))[:80],
                    "task_type": str(scenario.get("task_type", ""))[:80],
                    "budget": int(scenario.get("budget", 0) or 0),
                    "query_sha256": hashlib.sha256(
                        str(scenario.get("query", "")).encode("utf-8")
                    ).hexdigest(),
                })

                # The world model may rank a larger candidate set, but it can
                # never promote one. Every selected mutation is executed by the
                # same fixed benchmark before the configuration can change.
                current_config = dict(config)
                candidate_count = (
                    DREAMING_CANDIDATE_POOL
                    if self._world_model_controller is not None
                    else 1
                )
                candidates = [
                    self._mutate_dream_config(
                        current_config,
                        scenario,
                        candidate_index=_candidate,
                    )
                    for _candidate in range(candidate_count)
                ]
                rejected = self._history.rejected(current_config)
                fresh = [candidate for candidate in candidates
                         if self._history.fresh(candidate, rejected)]
                # Reuse the existing pool. Ordinary dreaming only expands it
                # when an exact rejection matched; exhausted pools fall back.
                if not fresh and rejected:
                    for candidate_index in range(candidate_count, DREAMING_CANDIDATE_POOL + 1):
                        candidate = self._mutate_dream_config(
                            current_config, scenario, candidate_index=candidate_index,
                        )
                        if self._history.fresh(candidate, rejected):
                            fresh.append(candidate)
                            break
                mutated_config = self._select_dream_candidate(
                    current_config,
                    fresh or candidates,
                )

                # Evaluate the mutation
                try:
                    result = evaluate(
                        mutated_config,
                        cases,
                        time_budget=DEFAULT_TIME_BUDGET_SECS,
                        benchmark_seed=AUTOTUNE_BENCHMARK_SEED,
                    )
                except Exception as exc:
                    evaluation_errors += 1
                    self._history.record(
                        current_config, mutated_config, current_result, None, False,
                    )
                    logger.warning("dream benchmark evaluation failed: %s", type(exc).__name__)
                    continue

                rejection = _benchmark_rejection(result, current_result, cases)
                improved = rejection is None and self._is_pareto_improvement(result, current_result)
                observed = None if rejection == "invalid_benchmark_measurement" else result
                self._history.record(
                    current_config, mutated_config, current_result, observed, improved,
                    rejection=rejection,
                )
                if rejection is None:
                    self._record_real_benchmark_transition(
                        current_config, mutated_config, current_result, result,
                    )

                # Context policies must Pareto-improve the real harness:
                # savings can never purchase lower evidence recall.
                if improved:
                    self._best_efficiency = result.context_efficiency
                    config = mutated_config
                    current_result = result
                    save_config(config, self._config_path)
                    improvements += 1
                    self._total_improvements += 1

                    # ── Pillar 4: Feed improvement to archetype optimizer ──
                    # Maps the improved autotune config weights to the archetype
                    # strategy table so they persist per-archetype across sessions.
                    if self._archetype_optimizer:
                        try:
                            updated = self._archetype_optimizer.current_weights()
                            # `w_res` is the 5th PRISM dimension (resonance).
                            # Added so per-archetype resonance priors actually
                            # flow back into the strategy table — without this
                            # mapping the autotune-found w_resonance values
                            # were silently dropped at this step.
                            key_map = {
                                "w_r": "w_recency", "w_f": "w_frequency",
                                "w_s": "w_semantic", "w_e": "w_entropy",
                                "w_res": "w_resonance",
                            }
                            for short, full in key_map.items():
                                if short in mutated_config:
                                    updated[full] = mutated_config[short]
                            self._archetype_optimizer.update_weights(updated)
                            # If we have a live engine reference, push the new
                            # resonance prior so the Rust 5D optimizer actually
                            # uses it (otherwise it cold-starts at 0.0 and
                            # ignores Python-side archetype priors).
                            engine = getattr(self, "_engine", None)
                            if engine is not None and hasattr(engine, "set_w_resonance"):
                                try:
                                    engine.set_w_resonance(
                                        float(updated.get("w_resonance", 0.0))
                                    )
                                except Exception:
                                    pass  # non-critical: don't break dreaming
                        except Exception:
                            pass  # non-critical: don't break dreaming

            wall_seconds = time.time() - t_start

            result = {
                "status": "completed",
                "dream_id": self._total_dreams,
                "experiments": experiments,
                "improvements": improvements,
                "evaluation_errors": evaluation_errors,
                "history_error": self._history.error,
                "baseline_efficiency": baseline.context_efficiency,
                "best_efficiency": self._best_efficiency,
                "wall_seconds": round(wall_seconds, 2),
                "experiment_scenarios_generated": len(experiment_scenarios),
                # Backward-compatible metric name. These remain proposal-only
                # and never enter the real evidence ledger.
                "synthetic_queries_generated": len(experiment_scenarios),
                "scenarios_evaluated": scenarios_evaluated,
                "total_dreams": self._total_dreams,
                "total_improvements": self._total_improvements,
                "world_model_guided_experiments": self._world_model_guided_experiments,
                "world_model_real_transitions": self._world_model_real_transitions,
                "world_model_dream_proposals": self._world_model_dream_proposals,
            }
            self._last_dream_result = dict(result)
            return result
        except Exception as e:
            result = {"status": "error", "error": str(e)}
            self._last_dream_result = dict(result)
            return result
        finally:
            # Always clear the in-progress flag even if we hit an unexpected error.
            self._dream_in_progress = False

    def stats(self) -> dict[str, Any]:
        last_status = None
        last_wall_seconds = None
        last_improvements = None
        last_error = None
        if self._last_dream_result:
            last_status = self._last_dream_result.get("status")
            last_wall_seconds = self._last_dream_result.get("wall_seconds")
            last_improvements = self._last_dream_result.get("improvements")
            if last_status == "error":
                last_error = self._last_dream_result.get("error")

        idle_seconds = time.time() - self._last_activity
        idle_remaining_s = max(0.0, DREAMING_IDLE_THRESHOLD_S - idle_seconds)
        cooldown_remaining_s = None
        if self._last_dream_at is not None:
            cooldown_remaining_s = max(
                0.0, self._cooldown_s - (time.time() - self._last_dream_at)
            )
        next_dream_in_s = max(idle_remaining_s, cooldown_remaining_s or 0.0)
        result = {
            "total_dreams": self._total_dreams,
            "total_improvements": self._total_improvements,
            "best_efficiency": self._best_efficiency,
            "idle_seconds": round(idle_seconds, 1),
            "will_dream": self.should_dream(),
            "next_dream_in_s": round(next_dream_in_s, 1),
            "dream_in_progress": self._dream_in_progress,
            "cooldown_s": round(self._cooldown_s, 1),
            "cooldown_remaining_s": (
                round(cooldown_remaining_s, 1)
                if cooldown_remaining_s is not None
                else None
            ),
            "last_check_at": self._last_check_at,
            "last_dream_at": self._last_dream_at,
            "last_status": last_status,
            "last_wall_seconds": last_wall_seconds,
            "last_improvements": last_improvements,
            "last_error": last_error,
            "history_error": self._history.error if self._history is not None else None,
            "world_model_guided_experiments": self._world_model_guided_experiments,
            "world_model_real_transitions": self._world_model_real_transitions,
            "world_model_dream_proposals": self._world_model_dream_proposals,
            "last_world_model_error": self._last_world_model_error,
        }
        if self._world_model_controller is not None:
            try:
                result["world_model"] = self._world_model_controller.stats()
            except Exception as exc:
                result["world_model"] = {"ready": False, "error": str(exc)}
        return result


# ═══════════════════════════════════════════════════════════════════════════
# ANYTIME-VALID SEQUENTIAL PROMOTION GATE FOR AUTOTUNE (MFRI / VILLE)
# ═══════════════════════════════════════════════════════════════════════════


class VerifiedAutotuneGate:
    """Sequential ONS betting e-process gate preventing multi-iteration benchmark p-hacking.

    A calibrated alternative to ``score > best_score`` acceptance across ``T`` autotune
    proposals. ``run_autotune`` does not call it yet; it still accepts on raw score.
    Uses summable Basel error spending ``delta_t = 6 * delta / (pi^2 * t^2)`` split between:
    1. Paired per-case efficiency-recall composite gain ``E[s_cand - s_inc] > 0``, and
    2. Recall: the paired control-barrier margin
       ``(r_cand - r_min) > (1 - kappa)(r_inc - r_min)`` AND the candidate's own level
       ``E[r_cand] > recall_floor``. The margin alone only contracts a deficit.
    """

    def __init__(
        self,
        *,
        total_delta: float = 0.05,
        recall_floor: float = 0.60,
        barrier_kappa: float = 0.25,
        score_variance_bound: float | None = None,
        recall_variance_bound: float | None = None,
    ) -> None:
        if not 0.0 < total_delta < 1.0:
            raise ValueError("total_delta must lie in (0, 1)")
        if not 0.0 < recall_floor < 1.0:
            raise ValueError("recall_floor must lie in (0, 1)")
        if not 0.0 < barrier_kappa < 1.0:
            raise ValueError("barrier_kappa must lie in (0, 1)")
        if score_variance_bound is not None and score_variance_bound <= 0.0:
            raise ValueError("score_variance_bound must be strictly positive")
        if recall_variance_bound is not None and recall_variance_bound <= 0.0:
            raise ValueError("recall_variance_bound must be strictly positive")
        self.total_delta = float(total_delta)
        self.recall_floor = float(recall_floor)
        self.barrier_kappa = float(barrier_kappa)
        self.score_variance_bound = (
            float(score_variance_bound) if score_variance_bound is not None else None
        )
        self.recall_variance_bound = (
            float(recall_variance_bound) if recall_variance_bound is not None else None
        )
        self._generation = 0

    @property
    def generation(self) -> int:
        return self._generation

    @staticmethod
    def _case_utility(case_entry: dict[str, Any]) -> float:
        recall = max(0.0, min(1.0, float(case_entry.get("recall", 0.0))))
        tokens = max(1, int(case_entry.get("tokens_used", 1)))
        n_sel = len(case_entry.get("selected", ()))
        eff_proxy = min(1.0, (n_sel / tokens) * 120.0) if n_sel > 0 else 0.0
        return max(0.0, min(1.0, 0.70 * recall + 0.30 * eff_proxy))

    def test_promotion(
        self,
        incumbent: BenchResult,
        candidate: BenchResult,
    ) -> dict[str, Any]:
        """Test paired per-case outcomes of ``candidate`` vs ``incumbent`` at generation ``t``."""
        from .e_value import BettingEProcess, QuadraticEnvelopeEProcess

        self._generation += 1
        t = self._generation
        delta_t = (6.0 * self.total_delta) / ((math.pi ** 2) * (t ** 2))
        delta_score = 0.50 * delta_t
        delta_recall = 0.50 * delta_t

        inc_map = {str(c.get("case_id", idx)): c for idx, c in enumerate(incumbent.per_case)}
        cand_map = {str(c.get("case_id", idx)): c for idx, c in enumerate(candidate.per_case)}
        shared_ids = [cid for cid in inc_map if cid in cand_map]

        score_proc: Any
        if self.score_variance_bound is not None:
            score_proc = QuadraticEnvelopeEProcess(
                null_mean=0.0,
                variance_bound=self.score_variance_bound,
                alpha=delta_score,
            )
        else:
            score_proc = BettingEProcess(
                null_risk=0.50, delta=delta_score
            )
        lo_b = -self.recall_floor - (1.0 - self.barrier_kappa) * (1.0 - self.recall_floor)
        span_b = 2.0 - self.barrier_kappa
        recall_proc: Any
        if self.recall_variance_bound is not None:
            recall_proc = QuadraticEnvelopeEProcess(
                null_mean=0.0,
                variance_bound=self.recall_variance_bound,
                alpha=delta_recall,
            )
        else:
            recall_proc = BettingEProcess(
                null_risk=(-lo_b) / span_b,
                delta=delta_recall,
            )
        # A positive margin only shrinks the recall deficit; from an incumbent below the
        # floor it admits a candidate that is still below it. Test the level directly too
        # (intersection-union with the margin, so it shares delta_recall).
        floor_proc = BettingEProcess(null_risk=self.recall_floor, delta=delta_recall)

        diffs: list[float] = []
        for cid in shared_ids:
            ic = inc_map[cid]
            cc = cand_map[cid]
            u_i = self._case_utility(ic)
            u_c = self._case_utility(cc)
            diff_u = u_c - u_i
            diffs.append(diff_u)
            if self.score_variance_bound is not None:
                score_proc.update(diff_u)
            else:
                score_proc.update(max(0.0, min(1.0, 0.5 * (1.0 + diff_u))))

            r_i = max(0.0, min(1.0, float(ic.get("recall", 0.0))))
            r_c = max(0.0, min(1.0, float(cc.get("recall", 0.0))))
            b_val = (r_c - self.recall_floor) - (1.0 - self.barrier_kappa) * (r_i - self.recall_floor)
            if self.recall_variance_bound is not None:
                recall_proc.update(b_val)
            else:
                recall_proc.update(max(0.0, min(1.0, (b_val - lo_b) / span_b)))
            floor_proc.update(r_c)

            if score_proc.rejected and recall_proc.rejected and floor_proc.rejected:
                break

        recall_ok = recall_proc.rejected and floor_proc.rejected
        promoted = score_proc.rejected and recall_ok
        return {
            "generation": t,
            "promoted": promoted,
            "cases_evaluated": len(diffs),
            "mean_utility_gain": round(sum(diffs) / max(1, len(diffs)), 6),
            "score_e_max": round(score_proc.max_wealth, 6),
            "recall_barrier_e_max": round(recall_proc.max_wealth, 6),
            "recall_floor_e_max": round(floor_proc.max_wealth, 6),
            "score_certified": score_proc.rejected,
            "recall_certified": recall_ok,
            "delta_total": round(delta_t, 8),
        }
