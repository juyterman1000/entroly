"""Tests for Wave-4 October-November 2026 arXiv mathematical integrations:
1. Zabolotnii (arXiv:2611.01637): Moment-orthogonal quadratic-envelope e-processes
   + VerifiedAutotuneGate variance-bounded paired promotion.
2. Schneider, Looser, Garin, Liu & Kuhn (arXiv:2610.07162): Exact O(N) SOCP
   drift-aware reference weighting + WRAP two-budget OT-phi DRO.
3. Donglei Du (arXiv:2610.04027): Dual-witnessed concave roofs & downward recovery
   for non-monotone quadratic DR-submodular knapsack selection."""

from __future__ import annotations

import math
import random
import pytest

from entroly.autotune import BenchResult, VerifiedAutotuneGate, reward_weighted_optimize
from entroly.e_value import QuadraticEnvelopeEProcess
from entroly.selection_roof import (
    evaluate_quadratic_sds,
    solve_certified_quadratic_knapsack,
    verify_roof_dual_certificate,
)
from entroly.verified_meta_optimizer import (
    compute_drift_aware_weights,
    estimate_episode_drift_rate,
    evaluate_wrap_dro_bound,
)


def _project_simplex(v: list[float]) -> list[float]:
    """Exact Euclidean projection onto the probability simplex Delta_N."""
    u = sorted(v, reverse=True)
    cssv = 0.0
    rho = 0
    for j, val in enumerate(u):
        cssv += val
        if val - (cssv - 1.0) / (j + 1) > 0.0:
            rho = j
    theta = (sum(u[: rho + 1]) - 1.0) / (rho + 1)
    return [max(0.0, x - theta) for x in v]


def test_quadratic_envelope_validation_and_unbounded_strict_positivity():
    with pytest.raises(ValueError):
        QuadraticEnvelopeEProcess(variance_bound=0.0)
    with pytest.raises(ValueError):
        QuadraticEnvelopeEProcess(envelope_c=0.24)
    with pytest.raises(ValueError):
        # Violates Pearson kurtosis > 1 + skewness^2 = 5.0:
        QuadraticEnvelopeEProcess(skewness=2.0, kurtosis_bound=4.9)

    proc = QuadraticEnvelopeEProcess(null_mean=0.0, variance_bound=1.0, envelope_c=0.26)
    # Step 1 has predictable lambda_1 == (0.0,) => exact factor == 1.0 even on outlier:
    r1 = proc.update(50.0)
    assert r1.factor == 1.0
    assert proc.next_bet()[0] > 0.0

    # Adversarial extreme negative jump (-10^5) on unbounded support stays strictly positive:
    r2 = proc.update(-100_000.0)
    assert r2.factor > 0.0
    assert proc.wealth > 0.0
    assert math.isfinite(proc.wealth)


def test_quadratic_envelope_anytime_type1_and_centering_robust_null():
    """Verify Ville's anytime Type-I bound P_0(exists t : M_t >= 1/alpha) <= alpha
    on unbounded Laplace streams and centering-perturbed nulls (Proposition 1)."""
    rng = random.Random(20261101)
    alpha = 0.05
    trials = 400
    horizon = 120

    # Laplace(0, b=1/sqrt(2)) has mean 0, variance 1.0, unbounded (-inf, +inf) tails:
    b_scale = 1.0 / math.sqrt(2.0)
    ever_crossed = 0
    for _ in range(trials):
        proc = QuadraticEnvelopeEProcess(null_mean=0.0, variance_bound=1.0, alpha=alpha)
        for _ in range(horizon):
            u = rng.random() - 0.5
            laplace_x = -b_scale * math.copysign(1.0, u) * math.log(1.0 - 2.0 * abs(u))
            if proc.update(laplace_x).rejected:
                ever_crossed += 1
                break
    assert ever_crossed / trials <= 0.065

    # Centering-robust factor: true mean is +0.10 > 0, covered by bias_radius=0.12:
    robust_crossed = 0
    for _ in range(300):
        proc_rob = QuadraticEnvelopeEProcess(
            null_mean=0.0,
            variance_bound=1.05,
            bias_radius=0.12,
            alpha=alpha,
        )
        for _ in range(100):
            if proc_rob.update(rng.gauss(0.10, 1.0)).rejected:
                robust_crossed += 1
                break
    assert robust_crossed / 300 <= 0.065


def test_moment_orthogonal_skewness_kurtosis_accelerates_detection():
    """Verify Proposition 3 of Zabolotnii (arXiv:2611.01637): on skewed shifted-Exp(1)
    errors (var=1, skewness=2, kurtosis=9), the 2D moment-orthogonal e-process achieves
    strictly higher power and earlier stopping than the 1D variance-only e-process."""
    rng = random.Random(261101637)
    alpha = 0.05
    horizon = 90
    trials = 250

    # Verify Type-I control under exact Exp(1) - 1 location null first:
    null_hits = 0
    for _ in range(250):
        p2 = QuadraticEnvelopeEProcess(
            null_mean=0.0,
            variance_bound=1.0,
            skewness=2.0,
            kurtosis_bound=9.0,
            alpha=alpha,
            two_sided=True,
        )
        for _ in range(horizon):
            eps = rng.expovariate(1.0) - 1.0
            if p2.update(eps).rejected:
                null_hits += 1
                break
    assert null_hits / 250 <= 0.075

    # Location shift delta = -0.32 on Exp(1) - 1 (or +0.32 with two_sided=True):
    # Note beta_2(delta) = delta^2 - gamma_1 * delta; for delta = -0.30 and gamma_1 = +2.0,
    # (gamma_1 - delta)^2 / (9 - 1 - 4) = (2.30)^2 / 4 = 1.3225 => 2.32x local Fisher info!
    pow_1d = 0
    pow_2d = 0
    stop_1d = 0
    stop_2d = 0
    for _ in range(trials):
        draws = [(rng.expovariate(1.0) - 1.0) - 0.30 for _ in range(horizon)]
        p1 = QuadraticEnvelopeEProcess(
            null_mean=0.0, variance_bound=1.0, alpha=alpha, two_sided=True
        )
        p2 = QuadraticEnvelopeEProcess(
            null_mean=0.0,
            variance_bound=1.0,
            skewness=2.0,
            kurtosis_bound=9.0,
            alpha=alpha,
            two_sided=True,
        )
        t1 = horizon
        t2 = horizon
        h1 = h2 = False
        for t, x in enumerate(draws, start=1):
            if (not h1) and p1.update(x).rejected:
                h1, t1 = True, t
            if (not h2) and p2.update(x).rejected:
                h2, t2 = True, t
        pow_1d += int(h1)
        pow_2d += int(h2)
        stop_1d += t1
        stop_2d += t2

    assert pow_2d > pow_1d + 35
    assert (stop_2d / trials) < (stop_1d / trials) - 10.0


def test_verified_autotune_gate_variance_bound_unlocks_small_sample_power():
    """Verify VerifiedAutotuneGate with score_variance_bound certifies consistent
    small-variance Pareto gains at N=45 cases while blocking placebo noise."""
    rng = random.Random(202611)
    n_cases = 45

    def make_bench(recalls: list[float], tok_list: list[int]) -> BenchResult:
        per_case = [
            {
                "case_id": f"c_{i}",
                "recall": recalls[i],
                "tokens_used": tok_list[i],
                "selected": ["f1", "f2", "f3"],
            }
            for i in range(len(recalls))
        ]
        avg_r = sum(recalls) / len(recalls)
        return BenchResult(
            context_efficiency=avg_r,
            recall_accuracy=avg_r,
            avg_wall_time_ms=1.0,
            total_tokens_used=sum(tok_list),
            total_information=avg_r * len(recalls),
            per_case=per_case,
        )

    # 1. Placebo null: zero true improvement with variance <= 0.0025 => <= alpha false promotions
    false_promos = 0
    for _ in range(80):
        gate = VerifiedAutotuneGate(
            total_delta=0.05,
            recall_floor=0.60,
            score_variance_bound=0.0025,
            recall_variance_bound=0.01,
        )
        inc_r = [0.78] * n_cases
        cand_r = [0.78 + rng.uniform(-0.04, 0.04) for _ in range(n_cases)]
        rep = gate.test_promotion(
            make_bench(inc_r, [360] * n_cases),
            make_bench(cand_r, [360] * n_cases),
        )
        false_promos += int(rep["promoted"])
    assert false_promos <= 5

    # 2. Consistent small-variance gain (+0.045 recall): quadratic-envelope gate promotes,
    #    whereas worst-case [-1, 1] linear betting lacks power at 45 cases:
    gate_var = VerifiedAutotuneGate(
        total_delta=0.05,
        recall_floor=0.60,
        score_variance_bound=0.0025,
        recall_variance_bound=0.01,
    )
    gate_lin = VerifiedAutotuneGate(
        total_delta=0.05, recall_floor=0.60, score_variance_bound=None
    )
    inc_b = make_bench([0.78] * n_cases, [400] * n_cases)
    cand_b = make_bench([0.825] * n_cases, [340] * n_cases)

    rep_var = gate_var.test_promotion(inc_b, cand_b)
    rep_lin = gate_lin.test_promotion(inc_b, cand_b)
    assert rep_var["promoted"] is True
    assert rep_lin["promoted"] is False


def test_drift_aware_socp_weights_match_global_simplex_optimum_and_wrap_dro():
    """Verify exact O(N) KKT SOCP solver (Schneider & Kuhn 2026, arXiv:2610.07162)
    against projected gradient descent on Delta_N and test WRAP DRO + autotune."""
    # Stationary rho == 0 => exact uniform weights 1/N:
    c0 = compute_drift_aware_weights(25, 0.0, beta=0.05)
    assert c0.active_window == 25
    assert abs(c0.effective_sample_size - 25.0) < 1e-12
    assert all(abs(w - 0.04) < 1e-12 for w in c0.weights)

    # Extreme drift rho >= sigma_beta => concentrates on latest observation K* == 1:
    c_ext = compute_drift_aware_weights(20, 5.0, beta=0.05)
    assert c_ext.active_window == 1
    assert c_ext.weights[-1] == 1.0

    # Verify global optimality against 2,500-step projected subgradient descent on Delta_N:
    for n, rho, beta in ((24, 0.006, 0.05), (35, 0.025, 0.02), (50, 0.08, 0.10)):
        cert = compute_drift_aware_weights(n, rho, beta=beta)
        sigma_b = math.sqrt(0.5 * math.log(2.0 / beta))
        w_pgd = [1.0 / n] * n
        best_pgd = math.inf
        for step in range(1, 2501):
            norm_w = math.sqrt(sum(x * x for x in w_pgd))
            obj = sum(rho * (n - i) * w_pgd[i] for i in range(n)) + sigma_b * norm_w
            best_pgd = min(best_pgd, obj)
            grad = [rho * (n - i) + sigma_b * (w_pgd[i] / max(1e-12, norm_w)) for i in range(n)]
            eta = 0.25 / math.sqrt(step)
            w_pgd = _project_simplex([w_pgd[i] - eta * grad[i] for i in range(n)])
        assert cert.risk_radius <= best_pgd + 1e-9
        assert abs(sum(cert.weights) - 1.0) < 1e-12
        assert all(w >= -1e-15 for w in cert.weights)

    # WRAP two-budget DRO decomposition (Theorem 3.6):
    wrap = evaluate_wrap_dro_bound(
        losses=[0.10, 0.30, 0.50],
        sensitivities=[1.0, 2.0, 3.0],
        weights=[0.2, 0.3, 0.5],
        eps_transport=0.05,
        tau_reweight=0.04,
        phi_second_deriv=1.0,
    )
    assert wrap["wrap_upper_loss"] > wrap["nominal_loss"]
    assert abs(wrap["transport_penalty"] - (0.2 * 1 + 0.3 * 2 + 0.5 * 3) * 0.05) < 1e-12

    # Drift-aware reward_weighted_optimize sheds stale Phase-1 regime after shift:
    episodes = []
    # Phase 1 (80 ancient episodes): w_r succeeded back then (r ~ 0.85):
    for t_i in range(80):
        episodes.append(
            {
                "t": float(t_i),
                "w": {"w_r": 0.70, "w_f": 0.10, "w_s": 0.10, "w_e": 0.10},
                "r": 0.85 + 0.02 * ((t_i % 3) - 1),
            }
        )
    # Phase 2 (25 mismatch episodes): codebase shifted, w_r now fails (r ~ -0.35):
    for t_i in range(80, 105):
        episodes.append(
            {
                "t": float(t_i),
                "w": {"w_r": 0.70, "w_f": 0.10, "w_s": 0.10, "w_e": 0.10},
                "r": -0.35 + 0.02 * ((t_i % 3) - 1),
            }
        )
    # Phase 3 (20 current episodes): w_s succeeds in new regime (r ~ 0.88):
    for t_i in range(105, 125):
        episodes.append(
            {
                "t": float(t_i),
                "w": {"w_r": 0.10, "w_f": 0.10, "w_s": 0.70, "w_e": 0.10},
                "r": 0.88 + 0.02 * ((t_i % 3) - 1),
            }
        )
    assert estimate_episode_drift_rate([e["r"] for e in episodes]) > 0.01
    cur = {"w_r": 0.25, "w_f": 0.25, "w_s": 0.25, "w_e": 0.25}
    res_fixed = reward_weighted_optimize(episodes, cur, drift_aware=False)
    res_drift = reward_weighted_optimize(episodes, cur, drift_aware=True)
    assert res_fixed is not None and res_drift is not None
    assert res_drift["optimal"]["w_s"] > res_fixed["optimal"]["w_s"] + 0.25


def test_concave_roof_soundness_and_downward_recovery_against_exact_boolean_opt():
    """Verify Donglei Du (arXiv:2610.04027) on 40 random non-monotone quadratic
    DR-submodular knapsack instances (n=11) against exact 2^11 enumeration."""
    rng = random.Random(261004027)
    n = 11
    ratios: list[float] = []

    for trial in range(40):
        rels = [round(rng.uniform(0.2, 2.5), 4) for _ in range(n)]
        costs = [round(rng.uniform(1.0, 5.0), 3) for _ in range(n)]
        budget = round(rng.uniform(4.0, 16.0), 3)
        edges: list[tuple[int, int, float]] = []
        # Include heavy subtractive regimes on half the trials so F is non-monotone:
        pen_scale = 2.2 if (trial % 2 == 0) else 0.7
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < 0.45:
                    edges.append((i, j, round(rng.uniform(0.1, pen_scale), 4)))

        cert = solve_certified_quadratic_knapsack(rels, edges, costs, budget, dual_iters=90)
        indep_roof = verify_roof_dual_certificate(
            rels, cert.canonical_edges, costs, budget, cert.dual_thetas
        )
        assert abs(indep_roof - cert.roof_upper_bound) < 1e-11
        assert cert.total_cost <= budget + 1e-9
        assert abs(evaluate_quadratic_sds(rels, edges, cert.selected_indices) - cert.primal_value) < 1e-11

        # Exact brute-force over all 2^11 = 2048 subsets:
        exact_opt = 0.0
        for mask in range(1 << n):
            c_sum = sum(costs[i] for i in range(n) if (mask >> i) & 1)
            if c_sum <= budget + 1e-12:
                sel = [i for i in range(n) if (mask >> i) & 1]
                val = evaluate_quadratic_sds(rels, edges, sel)
                if val > exact_opt:
                    exact_opt = val

        # 1. Soundness: dual-witnessed concave roof ALWAYS upper-bounds exact OPT!
        assert cert.primal_value <= exact_opt + 1e-9
        assert exact_opt <= cert.roof_upper_bound + 1e-9
        # 2. Recovery quality: exceeds Du Theorem 3.1 1/2 factor on every instance:
        assert cert.primal_value >= 0.5 * exact_opt - 1e-9
        if exact_opt > 1e-9:
            ratios.append(cert.primal_value / exact_opt)

    assert sum(ratios) / len(ratios) >= 0.94
