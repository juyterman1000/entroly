"""Tests for reference-null calibrated e-processes (arXiv:2609.32678),
restarted KT conformal martingales & SR e-detectors (arXiv:2609.27179),
OnlinePrism regime-shift resets, and offline arXiv HTML/MathJax parsing."""

from __future__ import annotations

import importlib.util
import math
import random
import sys
from pathlib import Path

import pytest

from entroly.e_value import (
    BettingEProcess,
    ReferenceNullCalibrator,
    RestartedConformalChangeDetector,
    calibrate_pivotal_conformal_threshold,
)
from entroly.online_learner import OnlinePrism

ROOT = Path(__file__).resolve().parents[1]


def _load_scanner_module():
    spec = importlib.util.spec_from_file_location(
        "arxiv_entroly_scanner",
        ROOT / "scripts" / "arxiv_entroly_scanner.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["arxiv_entroly_scanner"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_reference_null_calibrator_exact_rank_and_tie_equivalence():
    """Verify exact rational order-statistic rank k_{alpha, B} = ceil((1-alpha)*(B+1))
    and algebraic equivalence sequential_p_value(x) <= alpha <=> x > threshold(alpha)."""
    with pytest.raises(ValueError):
        ReferenceNullCalibrator([], horizon=10)
    with pytest.raises(ValueError):
        ReferenceNullCalibrator([1.0, 2.0], horizon=0)
    with pytest.raises(ValueError):
        ReferenceNullCalibrator([1.0, 2.0], horizon=2, template=[1.0, 1.0])

    # B = 19, alpha = 0.05 => (1 - 0.05) * 20 = 19 exactly:
    maxima = [1.0 + 0.25 * i for i in range(19)]
    cal = ReferenceNullCalibrator(maxima, horizon=25)
    q = cal.threshold(0.05)
    assert q == maxima[18]
    # Strict '>' required by Theorem 2.2:
    assert cal.rejects_at(10, q, 0.05) is False
    assert cal.rejects_at(10, q + 1e-9, 0.05) is True
    # Beyond horizon T = 25, calibrated stopping rule does not fire:
    assert math.isinf(cal.boundary_at(26, 0.05))
    assert cal.rejects_at(26, q + 100.0, 0.05) is False

    # Underfunded B = 10 at alpha = 0.05 => k = ceil(0.95 * 11) = 11 > B:
    cal_small = ReferenceNullCalibrator([1.5] * 10, horizon=10)
    assert math.isinf(cal_small.threshold(0.05))
    assert cal_small.rejects_at(5, 19.9, 0.05) is False
    assert cal_small.rejects_at(5, 20.0, 0.05) is True

    # Exact equivalence under arbitrary ties: B = 20, alpha = 0.10 => k = 19
    tied = [4.0] * 18 + [5.0, 5.0]
    cal_tied = ReferenceNullCalibrator(tied, horizon=10)
    for x in (3.9, 4.0, 4.5, 5.0, 5.0001):
        by_p = cal_tied.sequential_p_value(x) <= 0.10
        by_q = x > cal_tied.threshold(0.10)
        assert by_p == by_q


def test_reference_null_calibration_sharpens_ons_betting_power_with_valid_type_i():
    """Verify Ding et al. (2026, Theorem 2.2) on BettingEProcess:
    calibrated threshold q_hat_0.05 is strictly below Ville's 1/alpha = 20,
    maintains empirical Type-I error near alpha = 0.05, and boosts finite-horizon power."""
    horizon = 50
    alpha = 0.05
    null_risk = 0.10
    rng_cal = random.Random(20260932)

    ref_paths: list[list[float]] = []
    for _ in range(299):
        proc = BettingEProcess(null_risk=null_risk, delta=alpha)
        path = [
            proc.update(1.0 if rng_cal.random() < null_risk else 0.0).wealth
            for _ in range(horizon)
        ]
        ref_paths.append(path)

    cal = ReferenceNullCalibrator.from_trajectories(ref_paths)
    q_hat = cal.threshold(alpha)
    # Ville threshold is 20.0; reference-null calibration is substantially sharper:
    assert 1.5 < q_hat < 12.0

    # 1. Empirical Type-I error on fresh independent null streams:
    rng_null = random.Random(10101)
    null_trials = 400
    false_alarms = 0
    for _ in range(null_trials):
        proc = BettingEProcess(null_risk=null_risk, delta=alpha)
        for step in range(1, horizon + 1):
            w = proc.update(1.0 if rng_null.random() < null_risk else 0.0).wealth
            if cal.rejects_at(step, w, alpha):
                false_alarms += 1
                break
    assert false_alarms / null_trials <= 0.085

    # 2. Power comparison under moderate alternative p_alt = 0.23 over T = 50:
    rng_alt = random.Random(20202)
    alt_trials = 250
    ville_power = 0
    cal_power = 0
    for _ in range(alt_trials):
        losses = [1.0 if rng_alt.random() < 0.23 else 0.0 for _ in range(horizon)]
        proc = BettingEProcess(null_risk=null_risk, delta=alpha)
        hit_ville = False
        hit_cal = False
        for step, loss in enumerate(losses, start=1):
            rec = proc.update(loss)
            if rec.rejected:
                hit_ville = True
            if cal.rejects_at(step, rec.wealth, alpha):
                hit_cal = True
        ville_power += int(hit_ville)
        cal_power += int(hit_cal)

    assert cal_power > ville_power + 25


def test_pivotal_distribution_freeness_across_continuous_discrete_and_constant_nulls():
    """Verify exact algebraic martingale/e-detector identities (to 1e-12 over all 4^6
    bin paths) plus empirical PFA control across continuous, discrete, and constant nulls."""
    import itertools

    # 1. Exact combinatorial verification over all 4^6 = 4096 uniform bin trajectories
    #    (including active max_active_origins=4 stopped-martingale folding and PAVA):
    for direction in ("upper", "both"):
        vals_e: list[float] = []
        vals_sr: list[float] = []
        for seq in itertools.product((0.125, 0.375, 0.625, 0.875), repeat=6):
            det_exact = RestartedConformalChangeDetector(
                num_bins=4,
                direction=direction,
                max_active_origins=4,
            )
            rec = None
            for p_val in seq:
                rec = det_exact.update_p_value(p_val)
            assert rec is not None
            vals_e.append(rec.restart_e_value)
            vals_sr.append(rec.sr_detector)
        assert abs(sum(vals_e) / len(vals_e) - 1.0) < 1e-12
        assert abs(sum(vals_sr) / len(vals_sr) - 6.0) < 1e-12

    # 2. Pivotal calibration & distribution-free Type-I error across 3 exchangeable laws:
    horizon = 40
    alpha = 0.05
    cal = calibrate_pivotal_conformal_threshold(
        horizon=horizon,
        alpha=alpha,
        num_trajectories=199,
        num_bins=4,
        seed=777,
    )
    assert 1.5 < cal.threshold(alpha) < 15.0

    rng = random.Random(202609)
    generators = {
        "heavy_pareto": lambda: (1.0 - rng.random()) ** (-1.5),
        "discrete_ties": lambda: float(rng.choice((0, 0, 1, 1, 1, 2))),
        "constant_stream": lambda: 42.0,
    }

    for name, draw in generators.items():
        trials = 200
        false_rejects = 0
        for trial_idx in range(trials):
            det = RestartedConformalChangeDetector(
                alpha=alpha,
                arl_threshold=120.0,
                num_bins=4,
                calibrator=cal,
                max_active_origins=16,
                seed=9000 + trial_idx,
            )
            for _ in range(horizon):
                det.update(draw())
            if det.pfa_rejected:
                false_rejects += 1

        assert false_rejects / trials <= 0.095, f"excess Type-I on {name}"


def test_late_changepoint_restarted_detector_beats_unrestarted_conformal_martingale():
    """Verify Bhattacharyya & Ramdas (2026, arXiv:2609.27179) & Ding et al. Section 3.3:
    after 80 pre-change observations, restarted conformal martingales and SR e-detectors
    avoid pre-change dilution and detect shifts far faster than un-restarted base M_t^{(0)}."""
    pre_steps = 80
    post_steps = 50
    horizon = pre_steps + post_steps
    alpha = 0.05

    cal_restart = calibrate_pivotal_conformal_threshold(
        horizon=horizon,
        alpha=alpha,
        num_trajectories=199,
        use_restart_mixture=True,
        seed=31415,
    )
    cal_base = calibrate_pivotal_conformal_threshold(
        horizon=horizon,
        alpha=alpha,
        num_trajectories=199,
        use_restart_mixture=False,
        seed=27182,
    )

    rng = random.Random(202627179)
    trials = 100
    restart_delays: list[int] = []
    base_delays: list[int] = []
    est_origins: list[int] = []
    sr_detections = 0

    for idx in range(trials):
        stream = [rng.gauss(0.0, 1.0) for _ in range(pre_steps)] + [
            rng.gauss(2.2, 1.0) for _ in range(post_steps)
        ]
        det = RestartedConformalChangeDetector(
            alpha=alpha,
            arl_threshold=100.0,
            num_bins=4,
            calibrator=cal_restart,
            seed=5000 + idx,
        )
        delay_r = post_steps
        delay_b = post_steps
        hit_r = False
        hit_b = False
        last = None
        for t, x in enumerate(stream, start=1):
            last = det.update(x)
            if t > pre_steps:
                if (not hit_r) and cal_restart.rejects_at(t, last.restart_e_value, alpha):
                    delay_r = t - pre_steps
                    hit_r = True
                if (not hit_b) and cal_base.rejects_at(t, last.base_martingale, alpha):
                    delay_b = t - pre_steps
                    hit_b = True
        assert last is not None
        restart_delays.append(delay_r)
        base_delays.append(delay_b)
        est_origins.append(last.estimated_changepoint)
        sr_detections += int(det.arl_detected)

    mean_restart_delay = sum(restart_delays) / trials
    mean_base_delay = sum(base_delays) / trials
    median_origin = sorted(est_origins)[trials // 2]

    # Restarted conformal detector adapts much faster after late changepoint t=80:
    assert mean_restart_delay < mean_base_delay - 6.0
    assert sr_detections >= int(0.85 * trials)
    assert 65 <= median_origin <= 92


def test_online_prism_conformal_shift_reset_accelerates_post_shift_adaptation():
    """Verify OnlinePrism with enable_conformal_shift_reset refreshes stale Dirichlet
    inertia upon an abrupt reward drop and adapts faster to the new dimension."""
    rng = random.Random(2026)
    frozen_prism = OnlinePrism(eta=1.2, enable_conformal_shift_reset=False)
    adaptive_prism = OnlinePrism(
        eta=1.2,
        enable_conformal_shift_reset=True,
        shift_arl_threshold=25.0,
    )

    # Phase 1: 65 observations favoring w_recency with high reward (~0.88)
    c_phase1 = {"w_recency": 0.85, "w_frequency": 0.05, "w_semantic": 0.05, "w_entropy": 0.05}
    for _ in range(65):
        r = 0.88 + 0.04 * (rng.random() - 0.5)
        frozen_prism.observe(r, c_phase1)
        adaptive_prism.observe(r, c_phase1)

    # Phase 2: abrupt shift! 10 low-reward mismatch steps (~0.12), then w_semantic rewards (~0.85)
    c_mismatch = {"w_recency": 0.85, "w_frequency": 0.05, "w_semantic": 0.05, "w_entropy": 0.05}
    for _ in range(10):
        r_drop = 0.12 + 0.03 * (rng.random() - 0.5)
        frozen_prism.observe(r_drop, c_mismatch)
        adaptive_prism.observe(r_drop, c_mismatch)

    c_phase2 = {"w_recency": 0.05, "w_frequency": 0.05, "w_semantic": 0.85, "w_entropy": 0.05}
    for _ in range(25):
        r_new = 0.86 + 0.04 * (rng.random() - 0.5)
        frozen_prism.observe(r_new, c_phase2)
        adaptive_prism.observe(r_new, c_phase2)

    st = adaptive_prism.stats()
    assert st["shift_resets"] >= 1
    assert st["last_shift_step"] >= 66
    assert adaptive_prism.weights()["w_semantic"] > frozen_prism.weights()["w_semantic"] + 0.05


def test_arxiv_scanner_mathjax_cleaning_token_boundaries_and_antibot_guard():
    """Offline unit test for scripts/arxiv_entroly_scanner.py."""
    scanner = _load_scanner_module()

    sample_html = """
    <div id="dlpage">
      <div class="paging">Total of 8,000 entries : <span>1-2000</span></div>
      <dl id="articles">
        <dt><a href="/abs/2609.32678">arXiv:2609.32678</a> [<a href="/pdf/2609.32678">pdf</a>, <a href="https://arxiv.org/html/2609.32678v1">html</a>]</dt>
        <dd>
          <div class="meta">
            <div class="list-title mathjax"><span class="descriptor">Title:</span>
              Reference-Null Calibrated Thresholds for <span class="MathJax"><nobr><span class="math"><span>e</span></span></nobr></span><script type="math/tex">e</script>-Processes and Conformal Martingales
            </div>
            <div class="list-authors"><a href="/search">Runze Ding</a></div>
            <div class="list-subjects"><span class="descriptor">Subjects:</span> <span class="primary-subject">Statistics Theory (math.ST)</span>; Probability (math.PR)</div>
          </div>
        </dd>
        <dt><a href="/abs/2609.00001">arXiv:2609.00001</a></dt>
        <dd>
          <div class="meta">
            <div class="list-title mathjax"><span class="descriptor">Title:</span> Measure-valued Liouville equations on manifolds</div>
            <div class="list-authors"><a href="/search">A. Author</a></div>
            <div class="list-subjects"><span class="descriptor">Subjects:</span> <span class="primary-subject">Analysis of PDEs (math.AP)</span></div>
          </div>
        </dd>
      </dl>
    </div>
    """
    total, papers = scanner.parse_arxiv_list_html(sample_html)
    assert total == 8000
    assert len(papers) == 2
    assert papers[0].title == "Reference-Null Calibrated Thresholds for $e$-Processes and Conformal Martingales"
    assert papers[0].relevance_score > 10.0
    # Strict token boundary: "measure-valued" != "e-value", "Liouville" != "ville"
    assert papers[1].relevance_score == 0.0

    with pytest.raises(RuntimeError, match="BLOCKED"):
        scanner._assert_no_antibot_gate("<html></html>", 429, "https://arxiv.org/list/math/2026-09")
    with pytest.raises(RuntimeError, match="CAPTCHA"):
        scanner._assert_no_antibot_gate('<div class="g-recaptcha"></div>', 200, "https://arxiv.org/abs/1")
