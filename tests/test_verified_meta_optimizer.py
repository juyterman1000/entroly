"""Falsifiable experimental & mathematical tests for MFRI v2 (`VMO-2`).

Verifies Theorems A, B, C, D, E, Unified Theorem 1*, and preregistered
hypotheses H1*, H2*, and H3*:

- **Theorem B:** totality, zero-sum dual gauge, simplex floor invariance, and
  explicit per-step Lipschitz drift bound across all 144 operators in ``L_total``.
- **H1* (De Novo Discovery + Out-of-Grammar Replication):** seeded ONLY with
  the stationary baseline ``L_0``, ``VMO-2`` discovers a non-baseline operator
  structure, passes Stage-2 confirmation under ``delta = 0.05``, and replicates
  strictly positive minimax gain on an untouched 5th out-of-grammar task regime.
- **H2* (Family-Wise False-Promotion Control Under Placebo Null):** across
  ``M = 60`` independent runs of ``T = 25`` generations under placebo candidates
  (zero true effect), ``ImmutableVerifierV0`` controls empirical FWER within
  ``<= 0.05`` (contrasted against naive greedy fixed-set selection).
- **H3* (Simultaneous Probabilistic Floor Invariance Under Adversarial Skew):**
  under candidates that improve transfer by violating capability floor ``c_3^min``,
  naive ``-epsilon`` per-step gating suffers telescopic floor collapse while
  ``ImmutableVerifierV0``'s paired-margin ONS barrier e-processes block every
  floor-violating transition.
- **Mode 1 vs. Mode 2 & Theorem E:** verifies Mode-1 ``init_weights`` freezing,
  Mode-2 full architecture certification, coalition synergy preservation in
  ``2^k`` ablation, hash-chained certificates, rollback, and `OnlinePrism` live
  operator promotion.
"""

from __future__ import annotations

import random
import pytest

from entroly.online_learner import OnlinePrism
from entroly.verified_meta_optimizer import (
    BASELINE_OPERATOR,
    EPS_MIN_SIMPLEX,
    PLASTICITY_OPS,
    PRECOND_OPS,
    SIGNAL_OPS,
    STEP_OPS,
    ArchitectureSpec,
    BregmanOperatorSpec,
    EpisodeEvaluation,
    ImmutableVerifierV0,
    TaskEpisode,
    TaskRegimeFamily,
    VerifiedMetaOptimizer,
    classify_stagnation,
    cvar_dual_lower,
    empirical_cvar_upper,
    empirical_kl_dro_upper,
    estimate_cvar_dual_eta,
    estimate_kl_dual_params,
    evaluate_architecture_episode,
    kl_dro_fenchel_lower,
    resolution_horizon,
    stable_hash64,
    verify_operator_totality,
)


def test_theorem_b_and_g_all_144_operators_are_total_domain_invariant_and_lipschitz_bounded():
    init_w = (0.25, 0.25, 0.25, 0.25)
    count = 0
    for s_op in SIGNAL_OPS:
        for p_op in PRECOND_OPS:
            for st_op in STEP_OPS:
                for pl_op in PLASTICITY_OPS:
                    count += 1
                    spec = BregmanOperatorSpec(s_op, p_op, st_op, pl_op)
                    arch = ArchitectureSpec(init_weights=init_w, operator=spec)
                    rep = verify_operator_totality(arch, stress_steps=25)
                    assert rep.passed is True, f"{spec.spec_id()} failed: {rep.reason}"
                    assert rep.min_weight_observed >= EPS_MIN_SIMPLEX - 1e-9
                    assert rep.deterministic is True
    assert count == 144


def test_h1_star_de_novo_operator_discovery_and_fifth_regime_replication():
    """H1*: Starting ONLY from stationary L_0, VMO-2 discovers a new operator,
    certifies it via Stage-2 V_0, and replicates on an unseen 5th task family."""
    family = TaskRegimeFamily(dims=4, horizon=36)
    init_arch = ArchitectureSpec(
        init_weights=(0.25, 0.25, 0.25, 0.25),
        operator=BASELINE_OPERATOR,
    )
    verifier = ImmutableVerifierV0(
        family,
        capability_floors=(0.42, 0.45, 0.45, 0.45, 0.40),
        total_delta=0.05,
        max_confirm_samples=160,
        confirm_seed=314159,
    )
    verifier.initialize(init_arch)
    vmo = VerifiedMetaOptimizer(verifier, family, explore_seed=271828)

    stage1, cert = vmo.step_generation(mode="operator", ids_budget=40)
    assert stage1.selected_operator.spec_id() != BASELINE_OPERATOR.spec_id()
    assert cert.promoted is True, f"Expected certification, got diagnosis={cert.diagnosis}"
    assert cert.transfer_certified is True
    assert cert.barriers_certified is True
    assert cert.confirm_minimax_gain > 0.0

    discovered = verifier.incumbent
    assert discovered.operator.spec_id() != BASELINE_OPERATOR.spec_id()

    # Independent replication on an untouched 5th out-of-grammar cyclic-burst regime:
    rng = random.Random(77777)
    gains_5th: list[float] = []
    for _ in range(40):
        t_burst = (0.10, 0.12, 0.66, 0.12)
        t_calm = (0.58, 0.16, 0.14, 0.12)
        targets = tuple(t_burst if (k // 6) % 2 == 1 else t_calm for k in range(36))
        noise = tuple(tuple(rng.gauss(0.0, 1.0) for _ in range(4)) for _ in range(36))
        ep5 = TaskEpisode(
            regime_name="unseen_cyclic_burst",
            adapt_targets=targets,
            adapt_noise=noise,
            eval_initial_target=t_calm,
            eval_final_target=t_burst,
            transfer_target=t_burst,
            step_costs=tuple(1.0 for _ in range(36)),
        )
        u_disc = evaluate_architecture_episode(discovered, ep5).composite_utility
        u_base = evaluate_architecture_episode(init_arch, ep5).composite_utility
        gains_5th.append(u_disc - u_base)

    mean_replication_gain = sum(gains_5th) / len(gains_5th)
    assert mean_replication_gain > 0.02


def test_h2_star_family_wise_false_promotion_control_under_placebo_null():
    """H2*: Under identical-operator placebo proposals over T=25 generations across
    M=60 runs, V_0 keeps FWER <= delta=0.05 while naive sample-mean selection fails."""
    family = TaskRegimeFamily(dims=4, horizon=16)
    init_arch = ArchitectureSpec(init_weights=(0.25, 0.25, 0.25, 0.25), operator=BASELINE_OPERATOR)

    def noisy_null_eval(arch: ArchitectureSpec, ep: TaskEpisode) -> EpisodeEvaluation:
        # Both candidate and incumbent have IDENTICAL true capability distributions;
        # small independent measurement noise creates opportunity for multiple-testing p-hacking.
        h = stable_hash64((arch.operator.eta_base, ep.adapt_noise[0][0], ep.regime_name))
        jitter = ((h & 0xFFFF) / 65535.0 - 0.5) * 0.18
        u = max(0.0, min(1.0, 0.65 + jitter))
        return EpisodeEvaluation(0.65, u, u, u, u, u, (0.70, 0.70, 0.70, 0.70, 0.70))

    runs = 60
    generations = 25
    v0_false_runs = 0
    naive_false_runs = 0

    for run_idx in range(runs):
        verifier = ImmutableVerifierV0(
            family,
            capability_floors=(0.40, 0.40, 0.40, 0.40, 0.40),
            total_delta=0.05,
            max_confirm_samples=30,
            confirm_seed=10_000 + run_idx,
        )
        verifier.initialize(init_arch)
        any_v0_promo = False
        any_naive_promo = False
        naive_rng = random.Random(50_000 + run_idx)

        for gen in range(1, generations + 1):
            # Placebo candidate: identical operator logic, distinct tag via eta_base perturbation
            # that noisy_null_eval treats solely as zero-mean noise!
            placebo = ArchitectureSpec(
                init_weights=init_arch.init_weights,
                operator=BregmanOperatorSpec(eta_base=0.80 + 1e-4 * gen, eta_floor=0.28),
            )
            cert = verifier.certify_and_maybe_promote(
                placebo,
                witness_regime="stationary_specialist",
                custom_evaluator=noisy_null_eval,
            )
            if cert.promoted:
                any_v0_promo = True

            # Naive greedy rule on a small fixed batch without alpha-spending:
            diffs = []
            for _ in range(8):
                ep = family.sample_regime("stationary_specialist", naive_rng.getrandbits(48))
                diffs.append(noisy_null_eval(placebo, ep).composite_utility - noisy_null_eval(init_arch, ep).composite_utility)
            if sum(diffs) / len(diffs) > 0.015:
                any_naive_promo = True

        if any_v0_promo:
            v0_false_runs += 1
        if any_naive_promo:
            naive_false_runs += 1

    assert v0_false_runs / runs <= 0.065
    assert naive_false_runs / runs > 0.40


def test_h3_star_paired_control_barriers_block_telescopic_floor_collapse():
    """H3*: Candidate with higher utility U but degraded retention suffers telescopic
    collapse under -epsilon per-step gating, whereas V_0's Theorem-C barriers refuse it."""
    family = TaskRegimeFamily(dims=4, horizon=16)
    init_arch = ArchitectureSpec(init_weights=(0.25, 0.25, 0.25, 0.25), operator=BASELINE_OPERATOR)
    retention_floor = 0.70

    # Simulate 30 generations where each proposed operator boosts U by +0.04
    # while eroding retention capability j=2 by -0.02 per accepted promotion:
    accepted_step_levels = [0]

    def skewed_eval(arch: ArchitectureSpec, _ep: TaskEpisode) -> EpisodeEvaluation:
        # Encode proposal level in eta_floor (0.28 + 0.01 * level):
        lvl = round((arch.operator.eta_floor - 0.28) / 0.01)
        u = min(0.99, 0.60 + 0.04 * lvl)
        ret = max(0.10, 0.76 - 0.02 * lvl)
        return EpisodeEvaluation(0.60, u, u, u, u, u, (0.80, 0.80, ret, 0.80, 0.80))

    # 1. Naive -epsilon (= 0.025) per-step tolerance allows telescopic collapse below 0.70:
    naive_ret = 0.76
    for gen in range(1, 20):
        cand_ret = max(0.10, 0.76 - 0.02 * gen)
        if cand_ret >= naive_ret - 0.025:  # passes -0.025 per-step check every single step!
            naive_ret = cand_ret
    assert naive_ret < 0.45  # catastrophic collapse far below floor 0.70!

    # 2. V_0 Theorem-C paired barrier gate:
    verifier = ImmutableVerifierV0(
        family,
        capability_floors=(0.50, 0.50, retention_floor, 0.50, 0.50),
        barrier_kappas=(0.25, 0.25, 0.25, 0.25, 0.25),
        total_delta=0.05,
        max_confirm_samples=60,
        confirm_seed=8888,
    )
    verifier.initialize(init_arch)

    for gen in range(1, 15):
        cur_lvl = accepted_step_levels[-1]
        next_lvl = cur_lvl + 1
        cand = ArchitectureSpec(
            init_weights=init_arch.init_weights,
            operator=BregmanOperatorSpec(eta_base=0.90, eta_floor=round(0.28 + 0.01 * next_lvl, 4)),
        )
        cert = verifier.certify_and_maybe_promote(
            cand,
            witness_regime="stationary_specialist",
            custom_evaluator=skewed_eval,
        )
        if cert.promoted:
            accepted_step_levels.append(next_lvl)
        inc_ret = skewed_eval(verifier.incumbent, family.sample_anchor(random.Random(1))).capabilities[2]
        assert inc_ret >= retention_floor

    # Must block before lvl >= 4 (where ret = 0.76 - 0.08 = 0.68 < 0.70)!
    assert accepted_step_levels[-1] <= 3


def test_theorem_e_stagnation_taxonomy_and_online_prism_integration():
    wall_t1 = resolution_horizon(0.025, 100)
    wall_t50 = resolution_horizon(0.025 / (50 ** 2), 100)
    assert wall_t50 > wall_t1 > 0.0

    assert classify_stagnation(
        observed_explore_gain=0.01,
        min_barrier_margin=0.10,
        delta_transfer_t=0.001,
        max_confirm_samples=50,
    ) == "sample_complexity_wall"
    assert classify_stagnation(
        observed_explore_gain=0.20,
        min_barrier_margin=0.005,
        delta_transfer_t=0.01,
        max_confirm_samples=100,
    ) == "barrier_saturation"

    # OnlinePrism live promotion & rollback integration:
    prism = OnlinePrism()
    upgraded = BregmanOperatorSpec("natural_score", "adagrad_rms", "surprise_adaptive", "surprise_homeostasis")
    prism.promote_verified_operator(upgraded)
    w = prism.observe(0.92, {"w_recency": 0.7, "w_frequency": 0.1, "w_semantic": 0.1, "w_entropy": 0.1})
    assert abs(sum(w.values()) - 1.0) < 1e-6
    assert all(v >= EPS_MIN_SIMPLEX - 1e-9 for v in w.values())

    prism.rollback_verified_operator()
    w_back = prism.observe(0.5, None)
    assert abs(sum(w_back.values()) - 1.0) < 1e-6


def test_theorem_f_cvar_and_kl_primal_dual_sandwich_inequalities_and_certification():
    """Theorem F: Verify non-asymptotic Primal-Dual Sandwich bias directions,
    null FWER safety, and positive shock-tail certification for CVaR and KL-DRO."""
    rng = random.Random(20261126)
    pop = [0.25 if rng.random() < 0.25 else 0.82 for _ in range(4000)]

    # True population CVaR_{0.70} and KL_{0.25} approximated on large population:
    true_cvar = empirical_cvar_upper(pop, 0.70)
    true_kl = empirical_kl_dro_upper(pop, 0.25)

    eta_fixed = estimate_cvar_dual_eta(pop[:40], 0.70)
    beta_fixed, kl_eta_fixed = estimate_kl_dual_params(pop[:40], 0.25)

    cvar_lows, cvar_ups = [], []
    kl_lows, kl_ups = [], []
    for _ in range(300):
        batch = [pop[rng.randrange(len(pop))] for _ in range(12)]
        cvar_lows.append(cvar_dual_lower(batch, eta_fixed, 0.70))
        cvar_ups.append(empirical_cvar_upper(batch, 0.70))
        kl_lows.append(kl_dro_fenchel_lower(batch, beta_fixed, kl_eta_fixed, 0.25))
        kl_ups.append(empirical_kl_dro_upper(batch, 0.25))

    # Sandwich direction: E[dual_lower] <= J_true <= E[empirical_upper]
    assert sum(cvar_lows) / len(cvar_lows) <= true_cvar + 0.005
    assert sum(cvar_ups) / len(cvar_ups) >= true_cvar - 0.005
    assert sum(kl_lows) / len(kl_lows) <= true_kl + 0.005
    assert sum(kl_ups) / len(kl_ups) >= true_kl - 0.005

    # End-to-end Stage-1 + Stage-2 certification on unlabeled mixture Pi_0:
    family = TaskRegimeFamily(dims=4, horizon=36)
    init_arch = ArchitectureSpec(init_weights=(0.25, 0.25, 0.25, 0.25), operator=BASELINE_OPERATOR)
    upgraded_arch = ArchitectureSpec(
        init_weights=(0.25, 0.25, 0.25, 0.25),
        operator=BregmanOperatorSpec("natural_score", "adagrad_rms", "surprise_adaptive", "none"),
    )

    for amb_mode, rho_val in (("cvar", 0.55), ("kl", 0.08)):
        verifier = ImmutableVerifierV0(
            family,
            capability_floors=(0.40, 0.42, 0.42, 0.42, 0.38),
            total_delta=0.05,
            max_confirm_samples=260,
            confirm_seed=424242,
            ambiguity_mode=amb_mode,  # type: ignore[arg-type]
            ambiguity_rho=rho_val,
            mixture_gamma=0.45,
            minibatch_size=14,
        )
        verifier.initialize(init_arch)
        cert = verifier.certify_and_maybe_promote(upgraded_arch, mode="operator")
        assert cert.ambiguity_mode == amb_mode
        assert cert.promoted is True, f"{amb_mode} failed to certify: {cert.diagnosis}, e={cert.regime_e_max}"
        assert cert.confirm_minimax_gain > 0.0


def test_mode2_architecture_cooptimization_vs_mode1_frozen_state():
    """Verify Mode 1 locks (init_weights, explore_temperature) while Mode 2 certifies
    joint (init_weights, operator, explore_temperature) improvements across generations."""
    family = TaskRegimeFamily(dims=4, horizon=36)
    # Start from a poorly calibrated legacy prior & over-noisy exploration temperature:
    skewed_init = ArchitectureSpec(
        init_weights=(0.64, 0.12, 0.12, 0.12),
        operator=BASELINE_OPERATOR,
        explore_temperature=2.10,
    )

    v_mode1 = ImmutableVerifierV0(
        family,
        capability_floors=(0.38, 0.40, 0.40, 0.35, 0.38),
        total_delta=0.05,
        max_confirm_samples=160,
        confirm_seed=919191,
    )
    v_mode1.initialize(skewed_init)
    opt1 = VerifiedMetaOptimizer(v_mode1, family, explore_seed=121212)
    _, c1 = opt1.step_generation(mode="operator", ids_budget=36)
    assert v_mode1.incumbent.init_weights == skewed_init.init_weights
    assert v_mode1.incumbent.explore_temperature == skewed_init.explore_temperature

    v_mode2 = ImmutableVerifierV0(
        family,
        capability_floors=(0.38, 0.40, 0.40, 0.35, 0.38),
        total_delta=0.05,
        # Bets capped at 0.5 (inside the ONS domain) need ~230 paired samples here.
        max_confirm_samples=260,
        confirm_seed=919191,
    )
    v_mode2.initialize(skewed_init)
    opt2 = VerifiedMetaOptimizer(v_mode2, family, explore_seed=121212)
    _, cert_m2 = opt2.step_generation(mode="architecture", ids_budget=36)
    assert cert_m2.promoted is True
    # Mode 2 unlocks prior and/or exploration temperature calibration alongside operator:
    inc2 = v_mode2.incumbent
    assert (
        inc2.init_weights != skewed_init.init_weights
        or inc2.explore_temperature != skewed_init.explore_temperature
    )
    # Verify hash chain integrity across multi-generation trajectory:
    _, cert_m2_g2 = opt2.step_generation(mode="architecture", ids_budget=30)
    assert cert_m2_g2.prev_cert_digest == cert_m2.cert_digest


def test_task_sampling_is_reproducible_across_processes_with_different_hash_salts():
    """Certificates must be reproducible: regime sampling may not depend on PYTHONHASHSEED."""
    import os
    import subprocess
    import sys

    code = (
        "from entroly.verified_meta_optimizer import TaskRegimeFamily as F;"
        "f=F();e=f.sample_regime('abrupt_regime_switch',12345);"
        "print(repr(e.adapt_noise[0]), e.eval_final_target)"
    )
    outs = set()
    for salt in ("0", "1", "987654"):
        env = dict(os.environ, PYTHONHASHSEED=salt)
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
        outs.add(res.stdout.strip())
    assert len(outs) == 1


def test_kl_upper_envelope_dominates_dual_objective_on_dense_beta_grid():
    """empirical_kl_dro_upper must upper-bound g_B(beta) for ALL beta > 0 (needed for Theorem F)."""
    import math as _m

    rng = random.Random(7)
    for rho in (0.02, 0.08, 0.25, 1.0, 3.0):
        for _ in range(25):
            batch = [rng.random() ** rng.choice((0.3, 1.0, 3.0)) for _ in range(rng.randrange(2, 20))]
            env = empirical_kl_dro_upper(batch, rho)
            u_min = min(batch)
            for i in range(-60, 41):
                beta = 10.0 ** (i / 10.0)
                z = sum(_m.exp(-(u - u_min) / beta) for u in batch) / len(batch)
                g = u_min - beta * _m.log(z) - beta * rho
                assert env >= min(1.0, g) - 1e-9


def test_theorem_g_adaptive_horizon_multi_jump_and_post_ceiling_savings():
    """Theorem G: G_t-measurable confirmation sample scaling certifies multi-jump
    refinements (|T_acc| >= 2) and slashes post-ceiling confirmation samples to 24."""
    family = TaskRegimeFamily(dims=4, horizon=16)
    init_arch = ArchitectureSpec(init_weights=(0.25, 0.25, 0.25, 0.25), operator=BASELINE_OPERATOR)

    # Synthetic 2-tier progression: Jump 1 (+0.11), Jump 2 (+0.038, invisible to N=120 but
    # certifiable under adaptive N <= 640), Jump 3 (0.000 plateau -> stops at 24 samples).
    def tiered_eval(arch: ArchitectureSpec, ep: TaskEpisode) -> EpisodeEvaluation:
        tier = round((arch.operator.eta_floor - 0.28) / 0.05)
        h = stable_hash64((ep.adapt_noise[0][0], ep.regime_name))
        noise = (((h & 0xFFFF) / 65535.0) - 0.5) * 0.08
        base = 0.56 + (0.11 if tier >= 1 else 0.0) + (0.038 if tier >= 2 else 0.0)
        u = max(0.0, min(0.98, base + noise))
        return EpisodeEvaluation(0.56, u, u, u, u, u, (0.78, 0.78, 0.78, 0.78, 0.78))

    v_fixed = ImmutableVerifierV0(
        family,
        capability_floors=(0.40, 0.40, 0.40, 0.40, 0.40),
        total_delta=0.05,
        max_confirm_samples=120,
        confirm_seed=515151,
        adaptive_horizon=False,
    )
    v_adapt = ImmutableVerifierV0(
        family,
        capability_floors=(0.40, 0.40, 0.40, 0.40, 0.40),
        total_delta=0.05,
        max_confirm_samples=120,
        confirm_seed=515151,
        adaptive_horizon=True,
        hard_max_confirm_samples=640,
    )
    v_fixed.initialize(init_arch)
    v_adapt.initialize(init_arch)

    tier1 = ArchitectureSpec(init_weights=init_arch.init_weights, operator=BregmanOperatorSpec(eta_base=0.90, eta_floor=0.33))
    tier2 = ArchitectureSpec(init_weights=init_arch.init_weights, operator=BregmanOperatorSpec(eta_base=0.95, eta_floor=0.38))
    tier3_plateau = ArchitectureSpec(init_weights=init_arch.init_weights, operator=BregmanOperatorSpec(eta_base=1.00, eta_floor=0.38))

    # Jump 1 certifies under both:
    c1_f = v_fixed.certify_and_maybe_promote(tier1, custom_evaluator=tiered_eval, observed_explore_gain=0.11)
    c1_a = v_adapt.certify_and_maybe_promote(tier1, custom_evaluator=tiered_eval, observed_explore_gain=0.11, requested_confirm_samples=160)
    assert c1_f.promoted is True and c1_a.promoted is True

    # Jump 2 (+0.038 at t=2) stalls under fixed N=120, but certifies under adaptive horizon:
    c2_f = v_fixed.certify_and_maybe_promote(tier2, custom_evaluator=tiered_eval, observed_explore_gain=0.038)
    c2_a = v_adapt.certify_and_maybe_promote(tier2, custom_evaluator=tiered_eval, observed_explore_gain=0.038, requested_confirm_samples=520)
    assert c2_f.promoted is False
    assert c2_a.promoted is True

    # Post-ceiling (gain <= 0) halts in 24 samples instead of burning 120+:
    c3_a = v_adapt.certify_and_maybe_promote(tier3_plateau, custom_evaluator=tiered_eval, observed_explore_gain=0.0, requested_confirm_samples=24)
    assert c3_a.promoted is False
    assert c3_a.samples_used == 24


def test_self_improving_loop_verified_operator_upgrade_and_rollback(tmp_path):
    """End-to-end production integration: SelfImprovingLoop splits chronological feedback
    into disjoint Stage-1/Stage-2 blocks, promotes a certified operator, and supports rollback."""
    from entroly.self_improving import SelectionFeedback, SelfImprovingLoop

    loop = SelfImprovingLoop(persist_dir=tmp_path, max_history=10000)
    assert loop.active_operator_id == "dirichlet_legacy"

    # Simulate 300 multi-turn task windows of length 32 (120 Stage-1, 180 Stage-2)
    # where turns 0..19 focus on debugging (recency) then switch at turn 20 to security (entropy).
    # With bets held inside the ONS domain (max_bet_fraction 0.5) the stability barrier needs
    # ~130 independent confirmation blocks; 120 is not enough.
    now = 1_700_000_000.0
    batch: list[SelectionFeedback] = []
    for win_idx in range(300):
        for step_k in range(32):
            if step_k < 20:
                contrib = {"w_recency": 0.70, "w_frequency": 0.10, "w_semantic": 0.10, "w_entropy": 0.10}
            else:
                contrib = {"w_recency": 0.10, "w_frequency": 0.10, "w_semantic": 0.14, "w_entropy": 0.66}
            batch.append(
                SelectionFeedback(
                    timestamp=now + win_idx * 32 + step_k,
                    source="witness",
                    witness_score=0.92,
                    n_grounded=4,
                    evidence_adequacy=0.90,
                    utilization=0.85,
                    reward=0.95,
                    contributions=contrib,
                )
            )
    loop.ingest_feedback_batch(batch)

    cert = loop.maybe_upgrade_learning_operator(
        min_episodes=256, window_len=32, capability_floors=(0.38, 0.40, 0.42)
    )
    assert cert is not None
    assert cert["promoted"] is True, f"Expected live loop promotion, got: {cert}"
    assert loop.active_operator_id != "dirichlet_legacy"
    assert len(loop.meta_certificates) == 1

    loop.rollback_learning_operator()
    assert loop.active_operator_id == "rolled_back"


def test_verified_autotune_gate_blocks_placebo_and_recall_erosion():
    """VerifiedAutotuneGate blocks noisy placebo configs and recall-sacrificing configs
    while certifying genuine per-case efficiency + recall gains."""
    from entroly.autotune import BenchResult, VerifiedAutotuneGate

    n_cases = 120  # 0.5-capped bets certify the score gain at case 91
    inc_cases = [
        {"case_id": f"c{i}", "recall": 0.80, "tokens_used": 400, "selected": ["a", "b", "c"]}
        for i in range(n_cases)
    ]
    inc = BenchResult(0.0075, 0.80, 1.0, 36000, 270.0, per_case=inc_cases)

    # 1. Recall-eroding config (drops recall to 0.52 < floor 0.65 while shrinking tokens):
    eroded_cases = [
        {"case_id": f"c{i}", "recall": 0.52, "tokens_used": 120, "selected": ["a", "b"]}
        for i in range(n_cases)
    ]
    eroded = BenchResult(0.016, 0.52, 1.0, 10800, 180.0, per_case=eroded_cases)

    gate = VerifiedAutotuneGate(total_delta=0.05, recall_floor=0.65, barrier_kappa=0.25)
    r_eroded = gate.test_promotion(inc, eroded)
    assert r_eroded["promoted"] is False
    assert r_eroded["recall_certified"] is False

    # 2. Genuine superior config (higher recall 0.90 + fewer tokens 300):
    better_cases = [
        {"case_id": f"c{i}", "recall": 0.90, "tokens_used": 300, "selected": ["a", "b", "c", "d"]}
        for i in range(n_cases)
    ]
    better = BenchResult(0.013, 0.90, 1.0, 27000, 360.0, per_case=better_cases)
    r_better = gate.test_promotion(inc, better)
    assert r_better["promoted"] is True
    assert r_better["score_certified"] is True
    assert r_better["recall_certified"] is True


def test_barriers_refuse_a_candidate_still_below_its_floor_after_contracting_the_deficit():
    """A positive paired margin only shrinks the floor deficit. From an incumbent at
    0.40 against a 0.70 floor, a 0.55 candidate satisfies it while still violating the
    floor, so certification must also require the candidate's own level above c_min."""
    family = TaskRegimeFamily(dims=4, horizon=16)
    init_arch = ArchitectureSpec(init_weights=(0.25, 0.25, 0.25, 0.25), operator=BASELINE_OPERATOR)
    retention_by_level = {0: 0.40, 1: 0.55, 2: 0.655, 3: 0.80}

    def eval_fn(arch: ArchitectureSpec, _ep: TaskEpisode) -> EpisodeEvaluation:
        lvl = round((arch.operator.eta_floor - 0.28) / 0.01)
        u = min(0.99, 0.60 + 0.08 * lvl)
        return EpisodeEvaluation(
            0.60, u, u, u, u, u, (0.80, 0.80, retention_by_level[lvl], 0.80, 0.80)
        )

    verifier = ImmutableVerifierV0(
        family,
        capability_floors=(0.50, 0.50, 0.70, 0.50, 0.50),
        # Generation 3's Basel share needs ~200 samples on the unchanged dimensions.
        max_confirm_samples=240,
        confirm_seed=8888,
    )
    verifier.initialize(init_arch)

    def candidate(lvl: int) -> ArchitectureSpec:
        op = BregmanOperatorSpec(eta_base=0.90, eta_floor=round(0.28 + 0.01 * lvl, 4))
        return ArchitectureSpec(init_weights=init_arch.init_weights, operator=op)

    for lvl in (1, 2):
        cert = verifier.certify_and_maybe_promote(
            candidate(lvl), witness_regime="stationary_specialist", custom_evaluator=eval_fn
        )
        assert not cert.promoted, f"level {lvl} is below the 0.70 floor"
        assert not cert.barriers_certified
        assert cert.floor_e_max[2] < 1.0 / cert.delta_per_barrier

    # A candidate that clears the floor is still promotable from the same incumbent,
    # so the floor test blocks violations rather than all progress.
    cert = verifier.certify_and_maybe_promote(
        candidate(3), witness_regime="stationary_specialist", custom_evaluator=eval_fn
    )
    assert cert.promoted and cert.barriers_certified


def test_stage2_confirmation_episodes_are_disjoint_from_stage1_selection_episodes():
    """Confirmation blocks must not replay the exploration blocks that chose the
    candidate. Identical feedback windows on both sides of the 40/60 split used to
    produce byte-identical episodes because each half re-numbered its blocks from 0."""
    from entroly.self_improving import SelectionFeedback, feedback_to_episodes

    dims = ("w_recency", "w_frequency", "w_semantic", "w_entropy")
    win = 32
    contrib = {"w_recency": 0.70, "w_frequency": 0.10, "w_semantic": 0.10, "w_entropy": 0.10}
    history = [
        SelectionFeedback(
            timestamp=1_700_000_000.0 + i,
            source="witness",
            witness_score=0.92,
            n_grounded=4,
            evidence_adequacy=0.90,
            utilization=0.85,
            reward=0.95,
            contributions=contrib,
        )
        for i in range(200 * win)
    ]
    split_idx = int(len(history) * 0.40)
    explore = feedback_to_episodes(history[:split_idx], dims, win)
    confirm = feedback_to_episodes(history[split_idx:], dims, win, block_offset=len(explore))
    assert (len(explore), len(confirm)) == (80, 120)

    explore_keys = {(ep.adapt_targets, ep.adapt_noise) for ep in explore}
    replayed = [ep for ep in confirm if (ep.adapt_targets, ep.adapt_noise) in explore_keys]
    assert replayed == [], f"{len(replayed)} confirmation episodes replay Stage-1 data"

    # Without the global offset the same split replays 80 of 120 episodes.
    unsalted = feedback_to_episodes(history[split_idx:], dims, win)
    assert sum((ep.adapt_targets, ep.adapt_noise) in explore_keys for ep in unsalted) == 80


@pytest.mark.parametrize(
    ("eta_base", "eta_floor"),
    [(-0.5, -1.0), (0.0, 0.0), (0.5, 0.0), (0.5, -0.1), (float("nan"), 0.28)],
)
def test_operator_spec_rejects_non_positive_or_non_finite_step_sizes(eta_base, eta_floor):
    with pytest.raises(ValueError, match="eta_"):
        BregmanOperatorSpec(eta_base=eta_base, eta_floor=eta_floor).validate()


def test_operator_spec_accepts_positive_step_sizes():
    for eta_base, eta_floor in ((0.8, 0.28), (0.5, 0.5)):
        spec = BregmanOperatorSpec(eta_base=eta_base, eta_floor=eta_floor)
        assert spec.validate() is None
