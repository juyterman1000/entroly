//! Unified Context Optimizer — Rust implementation.
//!
//! # Differentiable Soft Bisection (primary path, τ ≥ 0.05)
//!
//! Find the dual variable λ* via 30-step bisection such that:
//!
//!   g(λ) = Σᵢ σ((sᵢ − λ·cᵢ) / τ) · cᵢ  −  B  =  0
//!
//! where sᵢ = w^T · featuresᵢ (pre-softcap linear score, same as REINFORCE) and
//! cᵢ = tokensᵢ. g is strictly monotone decreasing in λ, so bisection always
//! converges.
//!
//! λ* is the **exact Lagrange multiplier** for the token-budget constraint under
//! the continuous KKT relaxation of the 0/1 knapsack — a principled dual variable,
//! not a heuristic threshold. Note that it multiplies the *cost*: λ carries units
//! of value-per-token, so `sᵢ − λ·cᵢ` is a reduced cost. A constant score offset
//! `sᵢ − th` is a different rule and is only equivalent when every cᵢ is equal;
//! this header described that weaker form until now, while all three call sites
//! have always computed `σ((sᵢ − λ·cᵢ)/τ)`.
//!
//! After bisection, sort fragments by p_i = σ((sᵢ − λ*·cᵢ) / τ) descending —
//! equivalently by reduced cost, the LP-duality ordering — and greedily fill the
//! *hard* budget (context windows are hard limits).
//!
//! Complexity: O(30 · N) bisection + O(N log N) sort = O(N log N).
//!   ≈ 33× faster than the O(N × Q=1000) DP table for N=500.
//!
//! Train/test consistency: the same linear score sᵢ and the same σ(·/τ) appear
//! in the REINFORCE backward pass → no train/test mismatch.
//!
//! Convergence: as τ → 0, p_i → I(sᵢ > λ*·cᵢ) = I(sᵢ/cᵢ > λ*), so the greedy
//! fill recovers the exact density-sorted greedy — which is the ordering the
//! ½-approximation below refers to. (Under the `sᵢ − th` form it would instead
//! recover a *score*-sorted greedy, a different and weaker algorithm; that is why
//! the distinction is worth stating.) The objective here is linear (Σ sᵢ·xᵢ), i.e.
//! modular, so the better of density-greedy and the best feasible singleton
//! gives the classic ½-approximation from LP/Dantzig-style rounding. Density
//! greedy alone does not earn that bound. This is NOT (1-1/e), which requires
//! a submodular
//! objective. If redundancy/diversity terms are added to the score (making
//! it submodular), recovering the (1-1/e - ε) bound would additionally
//! require enumerating small subsets as greedy seeds; this file does not do
//! that, so ½ is the bound that applies.
//!
//! # Hard DP fallback (τ < 0.05)
//!
//! Bounded 0/1 DP with token-cost quantization: O(N × Q), Q = 1000.
//! It is exact only when the quantization granularity is one token; at larger
//! budgets it is a hard-budget-feasible approximation. Used when weights have
//! converged (τ is at floor) for maximum discrete precision at bounded memory.
//!
use crate::fragment::{compute_relevance, ContextFragment};
use std::collections::HashMap;

// ── Public types ──────────────────────────────────────────────────────────────

/// Weights for the four-dimensional relevance scoring.
pub struct ScoringWeights {
    pub recency: f64,
    pub frequency: f64,
    pub semantic: f64,
    pub entropy: f64,
}

impl Default for ScoringWeights {
    fn default() -> Self {
        ScoringWeights {
            recency: 0.30,
            frequency: 0.25,
            semantic: 0.25,
            entropy: 0.20,
        }
    }
}

/// Result of a knapsack optimization run.
pub struct KnapsackResult {
    pub selected_indices: Vec<usize>,
    pub total_tokens: u32,
    pub total_relevance: f64,
    pub(crate) _method: &'static str,
    /// Lagrange multiplier λ* for the budget constraint (soft path only; 0.0 for hard paths).
    /// Forward: p_i = σ((s_i − λ*·tokens_i) / τ)
    /// Store in EntrolyEngine and reuse in REINFORCE backward pass for exact consistency.
    pub lambda_star: f64,
    /// Adaptive Dual Gap Temperature signal: D(λ*) − primal (soft path only; 0.0 for hard).
    ///
    /// D(λ*) = τ · Σᵢ log(1 + exp((sᵢ−λ*·cᵢ)/τ)) + λ*·B  (log-sum-exp dual)
    /// primal = actual total relevance of selected fragments
    /// gap = D(λ*) − primal ∈ [0, τ·N·log(2)]
    ///
    /// gap ≈ 0 → weights converged, reduce temperature
    /// gap ≈ τ·N·log(2) → all p_i ≈ 0.5, maximum uncertainty, keep temperature high
    ///
    /// Used by ADGT (Adaptive Dual Gap Temperature) to replace the ad-hoc 0.995 schedule.
    pub dual_gap: f64,
    /// Dual Certificate: provable decomposition of the suboptimality gap.
    ///
    /// The dual gap D(λ*) − primal decomposes into three terms:
    ///
    ///   gap = rounding_loss + constraint_slack + relaxation_entropy
    ///
    /// where:
    ///   rounding_loss      = Σ pᵢ*·sᵢ − Σ_{i∈S} sᵢ   (cost of rounding probabilities to 0/1)
    ///   constraint_slack   = λ*·(B − Σ pᵢ*·cᵢ)        (price of budget under-use in the relaxation)
    ///   relaxation_entropy = τ·Σ H(pᵢ*)                (temperature tax from smooth relaxation)
    ///
    /// Identity: rounding_loss + constraint_slack + relaxation_entropy = dual_gap (exact).
    ///
    /// Each term is independently actionable:
    ///   high rounding_loss      → borderline fragments are nearly tied, selection is fragile
    ///   high constraint_slack   → soft solution under-uses budget, λ* may be too conservative
    ///   high relaxation_entropy → temperature too high, probabilities too uncertain
    pub dual_certificate: DualCertificate,
}

/// Provable decomposition of the knapsack suboptimality bound.
///
/// For the temperature-regularized Lagrangian relaxation, the free energy
/// decomposes as F* = E* − τ·S* (Jaynes 1957, MaxEnt principle). The three
/// terms in this certificate are the components of the gap between the dual
/// upper bound and the realized hard selection. Their sum equals `dual_gap`
/// exactly — this is an algebraic identity, not an approximation.
#[derive(Clone, Copy, Debug)]
pub struct DualCertificate {
    /// Σ pᵢ*·sᵢ − Σ_{i∈S} sᵢ: score lost by rounding probabilities to 0/1.
    pub rounding_loss: f64,
    /// λ*·(B − Σ pᵢ*·cᵢ): the Lagrange multiplier times the constraint slack.
    pub constraint_slack: f64,
    /// τ·Σᵢ H(pᵢ*): the entropy cost of the smooth relaxation.
    pub relaxation_entropy: f64,
    /// Σᵢ H(pᵢ*) where H(p) = −p·ln(p) − (1−p)·ln(1−p): total selection uncertainty.
    pub selection_entropy: f64,

    // ── Derived actionable signals ────────────────────────────────────────────────────────────

    /// Optimality grade: how close the hard selection is to the dual upper bound.
    ///   "A" (gap/primal < 1%)  → near-optimal, no room for improvement
    ///   "B" (< 5%)             → good, marginal gains possible
    ///   "C" (< 15%)            → acceptable, reranking or budget change may help
    ///   "D" (< 30%)            → suboptimal, investigate temperature or scoring
    ///   "F" (≥ 30%)            → poor, the optimizer is struggling
    pub quality_grade: &'static str,

    /// Budget pressure signal for the ADGT scheduler:
    ///   "expand"  → λ* is high and constraint is tight — more budget would help
    ///   "optimal" → budget is well-matched to available content
    ///   "slack"   → budget is underused, could shrink or add more fragments
    pub budget_pressure: &'static str,

    /// Temperature calibration signal:
    ///   "lower"      → entropy dominates the gap (>60%); τ is too high, probabilities too uncertain
    ///   "calibrated" → entropy is a moderate share of the gap; τ is well-tuned
    ///   "raise"      → entropy is negligible (<10%); selection is too sharp, may miss value
    pub temperature_signal: &'static str,
}

impl DualCertificate {
    pub fn zero() -> Self {
        DualCertificate {
            rounding_loss: 0.0,
            constraint_slack: 0.0,
            relaxation_entropy: 0.0,
            selection_entropy: 0.0,
            quality_grade: "A",
            budget_pressure: "optimal",
            temperature_signal: "calibrated",
        }
    }

    /// Construct a certificate from computed components, deriving the actionable signals.
    ///
    /// `primal_value`: realized hard selection score (Σ_{i∈S} sᵢ).
    /// `dual_gap`: D(λ*) − primal, the total suboptimality bound.
    /// `lambda_star`: the Lagrange multiplier for the budget constraint.
    pub fn from_components(
        rounding_loss: f64,
        constraint_slack: f64,
        relaxation_entropy: f64,
        selection_entropy: f64,
        primal_value: f64,
        dual_gap: f64,
        lambda_star: f64,
    ) -> Self {
        // ── Quality grade: gap relative to primal value ──
        let gap_ratio = if primal_value > 1e-12 {
            dual_gap / primal_value
        } else {
            0.0 // no selection → trivially optimal
        };
        let quality_grade = if gap_ratio < 0.01 {
            "A"
        } else if gap_ratio < 0.05 {
            "B"
        } else if gap_ratio < 0.15 {
            "C"
        } else if gap_ratio < 0.30 {
            "D"
        } else {
            "F"
        };

        // ── Budget pressure: is the constraint binding? ──
        let budget_pressure = if lambda_star > 0.1 && constraint_slack < dual_gap * 0.1 {
            "expand"
        } else if constraint_slack > dual_gap * 0.5 && dual_gap > 1e-9 {
            "slack"
        } else {
            "optimal"
        };

        // ── Temperature signal: what fraction of the gap is entropy? ──
        let entropy_share = if dual_gap > 1e-9 {
            relaxation_entropy / dual_gap
        } else {
            0.0
        };
        let temperature_signal = if entropy_share > 0.6 {
            "lower"
        } else if entropy_share < 0.1 {
            "raise"
        } else {
            "calibrated"
        };

        DualCertificate {
            rounding_loss,
            constraint_slack,
            relaxation_entropy,
            selection_entropy,
            quality_grade,
            budget_pressure,
            temperature_signal,
        }
    }
}

// ── Private helpers ───────────────────────────────────────────────────────────

/// Binary entropy H(p) = −p·ln(p) − (1−p)·ln(1−p), in nats.
/// Returns 0 at the boundaries p ∈ {0, 1} (by the convention 0·ln(0) = 0).
#[inline]
fn binary_entropy(p: f64) -> f64 {
    if p <= 0.0 || p >= 1.0 {
        return 0.0;
    }
    -(p * p.ln() + (1.0 - p) * (1.0 - p).ln())
}

/// Numerically stable sigmoid σ(x).
/// Clamped to [-500, 500] — no NaN, no Inf, no overflow.
#[inline]
fn sigmoid(x: f64) -> f64 {
    let x = x.clamp(-500.0, 500.0);
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

/// Raw linear score for a fragment, scaled by the per-fragment RL feedback multiplier.
///
/// This is the **pre-softcap** score — the same landscape used in the REINFORCE
/// backward pass. Feedback multipliers shift relative item values continuously,
/// making them smooth inputs to the soft bisection.
#[inline]
fn linear_score(frag: &ContextFragment, w: &ScoringWeights, fm: f64) -> f64 {
    (w.recency * frag.recency_score
        + w.frequency * frag.frequency_score
        + w.semantic * frag.semantic_score
        + w.entropy * frag.entropy_score)
        * fm.max(0.01)
}

// ── Public API ────────────────────────────────────────────────────────────────

/// Select the most valuable subset of fragments within the token budget.
///
/// `temperature` controls the forward-pass mode:
///   - `temperature < 0.05` → exact 0/1 DP (optimal, used at weight convergence)
///   - `temperature ≥ 0.05` → soft bisection (differentiable, consistent with PRISM)
///
/// `feedback_mults` maps fragment_id → per-fragment RL-learned value multiplier.
pub fn knapsack_optimize(
    fragments: &[ContextFragment],
    token_budget: u32,
    weights: &ScoringWeights,
    feedback_mults: &HashMap<String, f64>,
    temperature: f64,
) -> KnapsackResult {
    if fragments.is_empty() {
        return KnapsackResult {
            selected_indices: vec![],
            total_tokens: 0,
            total_relevance: 0.0,
            _method: "empty",
            lambda_star: 0.0,
            dual_gap: 0.0,
            dual_certificate: DualCertificate::zero(),
        };
    }

    // ── Pin handling: pinned fragments are always included first ─────────────
    let mut pinned_indices: Vec<usize> = Vec::new();
    let mut pinned_tokens: u32 = 0;
    let mut candidate_indices: Vec<usize> = Vec::new();

    for (i, frag) in fragments.iter().enumerate() {
        if frag.is_pinned {
            pinned_indices.push(i);
            pinned_tokens += frag.token_count;
        } else {
            candidate_indices.push(i);
        }
    }

    let remaining_budget = token_budget.saturating_sub(pinned_tokens);
    if remaining_budget == 0 || candidate_indices.is_empty() {
        let total_relevance = pinned_relevance(&pinned_indices, fragments, weights, feedback_mults);
        return KnapsackResult {
            selected_indices: pinned_indices,
            total_tokens: pinned_tokens,
            total_relevance,
            _method: "pinned_only",
            lambda_star: 0.0,
            dual_gap: 0.0,
            dual_certificate: DualCertificate::zero(),
        };
    }

    // ── Score candidates ─────────────────────────────────────────────────────
    // Soft path: pre-softcap linear score sᵢ (same landscape as REINFORCE).
    // Hard path: compute_relevance with softcap (matches the original DP inputs).
    let use_soft = temperature >= 0.05;

    let scored: Vec<(usize, f64)> = candidate_indices
        .iter()
        .filter_map(|&i| {
            let fm = feedback_mults
                .get(&fragments[i].fragment_id)
                .copied()
                .unwrap_or(1.0);
            let score = if use_soft {
                linear_score(&fragments[i], weights, fm)
            } else {
                compute_relevance(
                    &fragments[i],
                    weights.recency,
                    weights.frequency,
                    weights.semantic,
                    weights.entropy,
                    fm,
                )
            };
            if score > 0.0 && fragments[i].token_count > 0 {
                Some((i, score))
            } else {
                None
            }
        })
        .collect();

    // ── Selection ────────────────────────────────────────────────────────────
    let (_method, mut selected, lambda_star, dual_gap, dual_certificate) = if use_soft {
        let (sel, lam, gap, cert) =
            soft_bisection_select(&scored, fragments, remaining_budget, temperature);
        ("soft_bisection", sel, lam, gap, cert)
    } else if scored.len() <= 2000 {
        // knapsack_dp bounds its table by quantizing token costs into ~1000
        // bins.  With g=1 the original costs are preserved exactly; otherwise
        // the solver is approximate (with a real-token post-check for
        // feasibility) and must not advertise itself as exact.
        let method = if remaining_budget < 2000 {
            "exact_dp"
        } else {
            "quantized_dp"
        };
        (
            method,
            knapsack_dp(&scored, fragments, remaining_budget),
            0.0,
            0.0,
            DualCertificate::zero(),
        )
    } else {
        (
            "greedy_approx",
            knapsack_greedy(&scored, fragments, remaining_budget),
            0.0,
            0.0,
            DualCertificate::zero(),
        )
    };

    // Merge pinned + selected
    selected.extend(pinned_indices.iter());
    let total_tokens: u32 = selected.iter().map(|&i| fragments[i].token_count).sum();
    let total_relevance: f64 = selected
        .iter()
        .map(|&i| {
            let fm = feedback_mults
                .get(&fragments[i].fragment_id)
                .copied()
                .unwrap_or(1.0);
            compute_relevance(
                &fragments[i],
                weights.recency,
                weights.frequency,
                weights.semantic,
                weights.entropy,
                fm,
            )
        })
        .sum();

    KnapsackResult {
        selected_indices: selected,
        total_tokens,
        total_relevance,
        _method,
        lambda_star,
        dual_gap,
        dual_certificate,
    }
}

// ── Public bisection helper ───────────────────────────────────────────────────

/// Compute only the Lagrange dual variable λ* for a given budget target.
///
/// This is the pure bisection step, decoupled from selection. Callers that
/// use a different selection mechanism (e.g. IOS submodular greedy) can call
/// this after selection to get the λ* that makes the sigmoid model consistent
/// with the actual selection:
///
///   Find λ* ≥ 0 s.t. Σᵢ σ((sᵢ − λ*·tokensᵢ) / τ) · tokensᵢ = budget_target
///
/// The result is a meaningful proxy for IOS inclusion probability:
/// fragments with high σ((sᵢ − λ*·tokensᵢ)/τ) are the ones the sigmoid model
/// "expected" to be included given the actual budget consumed by IOS.
///
/// # Arguments
/// - `scored`: (fragment_idx, linear_score) pairs for all candidates
/// - `fragments`: fragment slice (for token counts)
/// - `budget_target`: typically the *actual* tokens used by IOS (not the full budget)
/// - `temperature`: current gradient temperature τ
///
/// Returns 0.0 if temperature < 0.05 (hard sel) or if all items fit (λ* = 0).
pub fn compute_lambda_star(
    scored: &[(usize, f64)],
    fragments: &[ContextFragment],
    budget_target: u32,
    temperature: f64,
) -> f64 {
    if temperature < 0.05 || scored.is_empty() || budget_target == 0 {
        return 0.0;
    }
    let tau = temperature.max(1e-4);
    let budget_f = budget_target as f64;

    let expected_tokens = |lambda: f64| -> f64 {
        scored
            .iter()
            .map(|&(idx, score)| {
                let tc = fragments[idx].token_count as f64;
                sigmoid((score - lambda * tc) / tau) * tc
            })
            .sum()
    };

    // Fast path: everything fits, so the constraint is not binding and its
    // shadow price is zero.
    //
    // This tested `expected_tokens(0.0) <= budget_f`, the same
    // probability-weighted count that let `soft_bisection_select` return an
    // over-budget selection. Here the consequence is different but not
    // cosmetic: λ* is stored as `last_lambda_star` and reused by the REINFORCE
    // backward pass, which recomputes p_i = σ((s_i − λ*·tokens_i)/τ) and
    // depends on it matching the forward pass for the advantage to be
    // unbiased. Reporting λ* = 0 while candidates were actually dropped makes
    // every p_i ≈ 1 and biases the gradient.
    //
    // Measured: fragments costing 1 + 1 + 50 against a target of 50 returned
    // λ* = 0 -- "not binding" -- while the selector dropped 50 of the 52
    // tokens. Feasibility is a property of the real token counts.
    let actual_tokens: u64 = scored
        .iter()
        .map(|&(idx, _)| fragments[idx].token_count as u64)
        .sum();
    if actual_tokens <= budget_target as u64 {
        return 0.0;
    }

    let max_score = scored
        .iter()
        .map(|&(_, s)| s)
        .fold(f64::NEG_INFINITY, f64::max);
    let min_tokens = scored
        .iter()
        .map(|&(idx, _)| fragments[idx].token_count as f64)
        .fold(f64::INFINITY, f64::min)
        .max(1.0);
    let mut hi = (max_score + 5.0 * tau) / (min_tokens * tau).max(1e-10);
    let mut iters = 0;
    while expected_tokens(hi) >= budget_f && iters < 60 {
        hi *= 2.0;
        iters += 1;
    }
    if expected_tokens(hi) >= budget_f {
        return 0.0;
    }

    let mut lo = 0.0_f64;
    for _ in 0..30 {
        let mid = (lo + hi) * 0.5;
        if expected_tokens(mid) > budget_f {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) * 0.5
}

/// Differentiable forward selector using exact Lagrange dual bisection.
///
/// # Full KKT derivation
///
/// The continuous relaxation of the 0/1 knapsack:
///   max   Σ pᵢ·sᵢ
///   s.t.  Σ pᵢ·tokensᵢ ≤ B,   pᵢ ∈ [0,1]
///
/// The Lagrangian (with λ ≥ 0 for the budget constraint):
///   L(p, λ) = Σ pᵢ·sᵢ − λ·(Σ pᵢ·tokensᵢ − B)
///            = Σ (sᵢ − λ·tokensᵢ)·pᵢ + λ·B
///
/// Maximizing over each pᵢ independently via sigmoid-smooth relaxation:
///   p*ᵢ = σ((sᵢ − λ·tokensᵢ) / τ)
///
/// This is the EXACT KKT condition for heterogeneous token counts.
/// Previous "additive threshold" version (p*ᵢ = σ((sᵢ − th*) / τ)) is only
/// exact when all tokens_i are equal — a bias-inducing simplification.
///
/// Dual feasibility: find λ* ≥ 0 such that Σ p*ᵢ·tokensᵢ = B.
/// g(λ) = Σ σ((sᵢ − λ·tokensᵢ)/τ)·tokensᵢ − B
/// dg/dλ = −1/τ · Σ p_i(1−p_i)·tokensᵢ² < 0  (strictly monotone → bisection converges)
///
/// Returns: (selected_indices, λ*, dual_gap, DualCertificate)
/// Caller stores λ* in EntrolyEngine.last_lambda_star for the REINFORCE backward pass,
/// which recomputes p_i = σ((s_i − λ*·tokens_i)/τ) for exact advantage estimation.
fn soft_bisection_select(
    scored: &[(usize, f64)],
    fragments: &[ContextFragment],
    budget: u32,
    temperature: f64,
) -> (Vec<usize>, f64, f64, DualCertificate) {
    let tau = temperature.max(1e-4);
    let budget_f = budget as f64;

    // g(λ) = Σ σ((sᵢ − λ·tokensᵢ)/τ)·tokensᵢ − B  (strictly decreasing in λ)
    let expected_tokens = |lambda: f64| -> f64 {
        scored
            .iter()
            .map(|&(idx, score)| {
                let tc = fragments[idx].token_count as f64;
                sigmoid((score - lambda * tc) / tau) * tc
            })
            .sum()
    };

    // Fast path: everything fits, so there is nothing to choose between.
    //
    // This tested `expected_tokens(0.0) <= budget_f`, which is
    // Σ σ(sᵢ/τ)·tokensᵢ -- a probability-weighted count. σ is strictly less
    // than 1, so the expected total is always strictly below the true total,
    // and a set that does not fit could still pass the test. It then returned
    // every item, and the caller received a hard selection over budget:
    // three fragments costing 1 + 1 + 50 against a budget of 50 gave an
    // expected 41.7, took the fast path, and reported total_tokens = 52.
    //
    // Feasibility is a property of the actual token counts, not of the soft
    // relaxation used to price them. `u64` because the sum of `u32` costs is
    // not bounded by `u32`.
    let actual_tokens: u64 = scored
        .iter()
        .map(|&(idx, _)| fragments[idx].token_count as u64)
        .sum();
    if actual_tokens <= budget as u64 {
        return (scored.iter().map(|&(idx, _)| idx).collect(), 0.0, 0.0, DualCertificate::zero());
    }

    // Find λ_hi s.t. g(λ_hi) < 0 (expected tokens < budget).
    let max_score = scored
        .iter()
        .map(|&(_, s)| s)
        .fold(f64::NEG_INFINITY, f64::max);
    let min_tokens = scored
        .iter()
        .map(|&(idx, _)| fragments[idx].token_count as f64)
        .fold(f64::INFINITY, f64::min)
        .max(1.0);
    let mut hi = (max_score + 5.0 * tau) / (min_tokens * tau).max(1e-10);
    let mut iters = 0;
    while expected_tokens(hi) >= budget_f && iters < 60 {
        hi *= 2.0;
        iters += 1;
    }
    if expected_tokens(hi) >= budget_f {
        return (knapsack_greedy(scored, fragments, budget), 0.0, 0.0, DualCertificate::zero());
    }

    // 30-step bisection on λ ∈ [0, hi]. Each iteration: O(N). Total: O(30·N).
    let mut lo = 0.0_f64;
    for _ in 0..30 {
        let mid = (lo + hi) * 0.5;
        if expected_tokens(mid) > budget_f {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let lambda_star = (lo + hi) * 0.5;

    // Compute exact KKT probabilities at λ*.
    // Sorting by p_i ≡ sorting by reduced cost (s_i − λ*·tokens_i) — LP duality ordering.
    let score_map: HashMap<usize, f64> = scored.iter().copied().collect();
    let mut with_probs: Vec<(usize, f64)> = scored
        .iter()
        .map(|&(idx, score)| {
            let tc = fragments[idx].token_count as f64;
            let p = sigmoid((score - lambda_star * tc) / tau);
            (idx, p)
        })
        .collect();

    // Ties break on fragment id, and the score comparison is a total order.
    //
    // `sort_unstable_by` does not preserve input order for equal elements, and
    // `partial_cmp(..).unwrap_or(Equal)` reported every tie -- and every NaN --
    // as equal. So when two fragments scored identically and only one fit in
    // the remaining budget, which one survived was decided by the sort's
    // partitioning of whatever order the input arrived in, not by this
    // algorithm. Two processes could then select differently from identical
    // input: `scripts/onboarding_self_dogfood.py` caught exactly that, reporting
    // total_tokens_saved 85459 against 85453 for one repository, one budget and
    // one code path. Six tokens is one boundary fragment.
    //
    // `total_cmp` also removes the NaN-equals-everything case, which made the
    // comparator non-transitive and left the resulting order unspecified.
    with_probs.sort_unstable_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| fragments[a.0].fragment_id.cmp(&fragments[b.0].fragment_id))
    });

    // Hard budget enforcement via greedy fill.
    let mut selected = Vec::with_capacity(with_probs.len());
    let mut remaining = budget;
    let mut primal_value = 0.0;
    for &(idx, _) in &with_probs {
        let tc = fragments[idx].token_count;
        if tc <= remaining {
            selected.push(idx);
            remaining -= tc;
            // Primal value: realized hard-selection objective Σ s_i.
            // Previous code used p_i·s_i (soft relaxation), which systematically
            // underestimates the primal and inflates the ADGT dual gap.
            let s_i = score_map.get(&idx).copied().unwrap_or(0.0);
            primal_value += s_i;
        }
        if remaining == 0 {
            break;
        }
    }

    // ── Dual Certificate decomposition ────────────────────────────────────────
    //
    // The dual value D(λ*) = τ·Σ log(1 + exp(zᵢ)) + λ*·B decomposes exactly:
    //
    //   D(λ*) = Σ pᵢ·sᵢ + λ*·(B − Σ pᵢ·cᵢ) + τ·Σ H(pᵢ)
    //
    // Proof: τ·log(1+exp(z)) = p·τ·z + τ·H(p) for p = σ(z), where
    // H(p) = −p·ln(p) − (1−p)·ln(1−p). Substitute z = (s−λ*·c)/τ, sum, add λ*·B.
    //
    // The gap D(λ*) − primal decomposes into three independently actionable terms:
    //   rounding_loss      = Σ pᵢ·sᵢ − primal   (soft vs hard score difference)
    //   constraint_slack   = λ*·(B − Σ pᵢ·cᵢ)   (budget under-use in relaxation)
    //   relaxation_entropy = τ·Σ H(pᵢ)           (temperature cost)
    let mut relaxed_primal = 0.0_f64;
    let mut expected_cost = 0.0_f64;
    let mut total_entropy = 0.0_f64;
    let mut dual_value = lambda_star * budget_f;

    for &(idx, score) in scored {
        let tc = fragments[idx].token_count as f64;
        let z = (score - lambda_star * tc) / tau;
        let p = sigmoid(z);

        relaxed_primal += p * score;
        expected_cost += p * tc;
        total_entropy += binary_entropy(p);

        // D(λ*) per-fragment: τ·log(1 + exp(z)), numerically stable
        dual_value += tau * if z > 20.0 { z } else { (1.0_f64 + z.exp()).ln() };
    }

    let dual_gap = (dual_value - primal_value).max(0.0);
    let rounding_loss = relaxed_primal - primal_value;
    let constraint_slack = lambda_star * (budget_f - expected_cost);
    let relaxation_entropy = tau * total_entropy;

    let cert = DualCertificate::from_components(
        rounding_loss,
        constraint_slack,
        relaxation_entropy,
        total_entropy,
        primal_value,
        dual_gap,
        lambda_star,
    );

    (selected, lambda_star, dual_gap, cert)
}

// ── Hard DP fallback (τ < 0.05) ──────────────────────────────────────────────

/// Bounded 0/1 knapsack DP with token-cost quantization.
///
/// Quantize costs into Q=1000 budget bins to bound the DP table at N×1000.
/// When the granularity is one token this is the ordinary exact 0/1 DP.
/// For larger granularities the cost rounding changes the discrete problem, so
/// no objective-approximation ratio is claimed here.  The post-DP guard below
/// does guarantee feasibility in the original token units.
///
/// Small fragments (token_count < granularity) are "free" items:
/// always included, real cost subtracted from budget. This prevents
/// the 12.8× cost-inflation artifact of ceiling-division quantization.
fn knapsack_dp(scored: &[(usize, f64)], fragments: &[ContextFragment], budget: u32) -> Vec<usize> {
    const Q: u32 = 1000;
    let g = (budget / Q).max(1);

    let mut free_items: Vec<usize> = Vec::new();
    let mut free_rels: Vec<f64> = Vec::new();
    let mut free_tokens: u32 = 0;
    let mut dp_items: Vec<(usize, i64, usize)> = Vec::new(); // (idx, value, quantized_cost)

    for &(idx, rel) in scored {
        let tc = fragments[idx].token_count;
        let quantized_cost = tc / g;
        if quantized_cost == 0 {
            free_items.push(idx);
            free_rels.push(rel);
            free_tokens = free_tokens.saturating_add(tc);
        } else {
            let qb_max = (budget / g) as usize;
            if quantized_cost as usize <= qb_max {
                dp_items.push((idx, (rel * 10_000.0) as i64, quantized_cost as usize));
            }
        }
    }

    // Free items are individually tiny, but many of them can still exceed the
    // budget together. In that case admit the densest ones that fit, keeping
    // their original order.
    if free_tokens > budget {
        let density = |k: usize| free_rels[k] / fragments[free_items[k]].token_count.max(1) as f64;
        let mut order: Vec<usize> = (0..free_items.len()).collect();
        order.sort_by(|&a, &b| density(b).total_cmp(&density(a)).then(a.cmp(&b)));
        let mut admit = vec![false; free_items.len()];
        free_tokens = 0;
        for k in order {
            let tc = fragments[free_items[k]].token_count;
            if free_tokens + tc <= budget {
                admit[k] = true;
                free_tokens += tc;
            }
        }
        let mut k = 0;
        free_items.retain(|_| {
            k += 1;
            admit[k - 1]
        });
    }

    let adjusted_budget = budget.saturating_sub(free_tokens);
    if adjusted_budget == 0 || dp_items.is_empty() {
        return free_items;
    }

    let qb = (adjusted_budget / g) as usize;
    let n = dp_items.len();
    let mut prev = vec![0i64; qb + 1];
    let mut keep = vec![vec![false; qb + 1]; n];

    for i in 0..n {
        let mut curr = prev.clone();
        let (_, value, cost) = dp_items[i];
        for w in cost..=qb {
            if prev[w - cost] + value > curr[w] {
                curr[w] = prev[w - cost] + value;
                keep[i][w] = true;
            }
        }
        prev = curr;
    }

    let free_count = free_items.len();
    let mut selected = free_items;
    let mut w = qb;
    for i in (0..n).rev() {
        if keep[i][w] {
            let (orig_idx, _, cost) = dp_items[i];
            selected.push(orig_idx);
            w -= cost;
        }
    }

    // Post-DP budget guard: floor-division quantization can let the real
    // token total exceed the hard budget by up to K×(g−1) tokens. Trim
    // last-selected DP items (lowest backtrace priority) until it fits.
    while selected.len() > free_count {
        let real: u32 = selected.iter().map(|&i| fragments[i].token_count).sum();
        if real <= budget {
            break;
        }
        selected.pop();
    }

    selected
}

/// Greedy approximation for very large sets (N > 2000) under hard τ.
///
/// For a modular 0/1 knapsack objective, density-greedy by itself has no 1/2
/// guarantee: one tiny high-density item can block a much more valuable item
/// whose cost is the whole budget.  The classic constant-factor repair is to
/// return the better of (a) the density-greedy feasible set and (b) the best
/// feasible singleton.  That earns the 1/2 bound against the optimal modular
/// knapsack value while preserving O(N log N) time.
fn knapsack_greedy(
    scored: &[(usize, f64)],
    fragments: &[ContextFragment],
    budget: u32,
) -> Vec<usize> {
    let mut density: Vec<(usize, f64)> = scored
        .iter()
        .filter(|&&(idx, rel)| {
            rel.is_finite() && rel > 0.0 && fragments[idx].token_count <= budget
        })
        .map(|&(idx, rel)| (idx, rel / fragments[idx].token_count.max(1) as f64))
        .collect();
    // Total order, ties broken on fragment id -- see the note in
    // `knapsack_soft_bisection`. Density ties are more likely here, not less:
    // equal-relevance fragments of equal length produce byte-identical ratios.
    density.sort_unstable_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| fragments[a.0].fragment_id.cmp(&fragments[b.0].fragment_id))
    });

    let score_by_index: HashMap<usize, f64> = scored
        .iter()
        .copied()
        .filter(|(_, rel)| rel.is_finite() && *rel > 0.0)
        .collect();

    let mut selected = Vec::new();
    let mut remaining = budget;
    let mut greedy_value = 0.0_f64;
    for (idx, _) in density {
        if fragments[idx].token_count <= remaining {
            selected.push(idx);
            remaining -= fragments[idx].token_count;
            greedy_value += score_by_index.get(&idx).copied().unwrap_or(0.0);
        }
        if remaining == 0 {
            break;
        }
    }

    let best_singleton = scored
        .iter()
        .filter(|&&(idx, rel)| {
            rel.is_finite()
                && rel > 0.0
                && fragments[idx].token_count <= budget
        })
        .max_by(|&&(idx_a, rel_a), &&(idx_b, rel_b)| {
            rel_a
                .total_cmp(&rel_b)
                .then_with(|| {
                    // max_by chooses the greater element; reverse the id
                    // comparison so the lexicographically smaller id wins ties.
                    fragments[idx_b]
                        .fragment_id
                        .cmp(&fragments[idx_a].fragment_id)
                })
        })
        .copied();

    if let Some((singleton_idx, singleton_value)) = best_singleton {
        if singleton_value > greedy_value {
            return vec![singleton_idx];
        }
    }
    selected
}

/// Compute total relevance for pinned fragments only.
fn pinned_relevance(
    pinned: &[usize],
    fragments: &[ContextFragment],
    weights: &ScoringWeights,
    feedback_mults: &HashMap<String, f64>,
) -> f64 {
    pinned
        .iter()
        .map(|&i| {
            let fm = feedback_mults
                .get(&fragments[i].fragment_id)
                .copied()
                .unwrap_or(1.0);
            compute_relevance(
                &fragments[i],
                weights.recency,
                weights.frequency,
                weights.semantic,
                weights.entropy,
                fm,
            )
        })
        .sum()
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    /// λ* is the shadow price of the budget constraint, and the REINFORCE
    /// backward pass reuses it.
    ///
    /// `compute_lambda_star` returned 0 -- "not binding" -- whenever the
    /// probability-weighted token count fit, even when the real one did not.
    /// The backward pass recomputes p_i = σ((s_i − λ*·tokens_i)/τ) from this
    /// value and depends on it matching the forward pass for the advantage
    /// `(action − p_exact) · R` to be unbiased. λ* = 0 makes every p_i ≈ 1.
    #[test]
    fn lambda_star_is_zero_only_when_everything_actually_fits() {
        let weights = ScoringWeights::default();
        let mk = |id: &str, tokens: u32, score: f64| {
            let mut f = ContextFragment::new(id.into(), "c".into(), tokens, "".into());
            f.recency_score = score;
            f.frequency_score = score;
            f.semantic_score = score;
            f.entropy_score = score;
            f
        };
        let items = vec![mk("a", 1, 0.9), mk("b", 1, 0.5), mk("c", 50, 0.7)];
        let scored: Vec<(usize, f64)> = items
            .iter()
            .enumerate()
            .map(|(i, f)| (i, linear_score(f, &weights, 1.0)))
            .collect();
        let total: u32 = items.iter().map(|f| f.token_count).sum();
        assert_eq!(total, 52, "fixture must not fit in the binding case");

        // Binding: 52 tokens of candidates against a 50 target.
        let binding = compute_lambda_star(&scored, &items, 50, 0.5);
        assert!(
            binding > 0.0,
            "the budget binds -- 52 tokens against 50 -- so the shadow price              cannot be zero, got {binding}"
        );

        // Not binding: a target that fits every candidate.
        let slackful = compute_lambda_star(&scored, &items, total, 0.5);
        assert_eq!(
            slackful, 0.0,
            "when every candidate fits, the constraint is not binding"
        );
    }



    /// Feasibility is a property of the real token counts, not of the soft
    /// relaxation used to price them.
    ///
    /// The fast path asked whether `Σ σ(sᵢ/τ)·tokensᵢ ≤ B` before returning
    /// every item. σ is strictly below 1, so that expected total is always
    /// below the true total and a set that does not fit could still pass.
    /// Measured: fragments costing 1 + 1 + 50 against a budget of 50 priced at
    /// an expected 41.7, took the fast path, and returned `total_tokens = 52`.
    /// Overrunning the budget is precisely what overflows a context window.
    #[test]
    fn the_include_everything_fast_path_checks_real_tokens_not_expected_tokens() {
        let weights = ScoringWeights::default();
        let mk = |id: &str, tokens: u32, score: f64| {
            let mut f = ContextFragment::new(id.into(), "c".into(), tokens, "".into());
            f.recency_score = score;
            f.frequency_score = score;
            f.semantic_score = score;
            f.entropy_score = score;
            f
        };

        let items = vec![mk("a", 1, 0.9), mk("b", 1, 0.5), mk("c", 50, 0.7)];
        let budget = 50;
        assert_eq!(
            items.iter().map(|f| f.token_count).sum::<u32>(),
            52,
            "fixture must not fit, or it proves nothing"
        );

        let soft = knapsack_optimize(&items, budget, &weights, &no_feedback(), 0.5);
        assert!(
            soft.total_tokens <= budget,
            "soft bisection returned {} tokens against a budget of {budget}",
            soft.total_tokens
        );

        // And when everything genuinely fits, the fast path must still take it.
        let fits = vec![mk("a", 1, 0.9), mk("b", 1, 0.5), mk("c", 10, 0.7)];
        let all = knapsack_optimize(&fits, 50, &weights, &no_feedback(), 0.5);
        assert_eq!(all.selected_indices.len(), 3, "a set that fits must be kept whole");
        assert_eq!(all.total_tokens, 12);
    }

    /// Degenerate inputs a caller can actually produce. Each of these is a
    /// classic way a knapsack implementation goes wrong: a zero budget, an item
    /// that cannot fit, zero-cost items (density divides by weight), and
    /// non-finite scores arriving from an upstream model.
    #[test]
    fn degenerate_inputs_never_overrun_the_budget_or_produce_nonsense() {
        let weights = ScoringWeights::default();
        let mk = |id: &str, tokens: u32, score: f64| {
            let mut f = ContextFragment::new(id.into(), "c".into(), tokens, "".into());
            f.recency_score = score;
            f.frequency_score = score;
            f.semantic_score = score;
            f.entropy_score = score;
            f
        };

        for temperature in [0.0_f64, 0.5] {
            // Zero budget: nothing may be selected.
            let items = vec![mk("a", 10, 0.9), mk("b", 20, 0.8)];
            let r = knapsack_optimize(&items, 0, &weights, &no_feedback(), temperature);
            assert_eq!(r.total_tokens, 0, "zero budget selected {} tokens", r.total_tokens);
            assert!(r.selected_indices.is_empty());

            // Every item larger than the budget: still nothing.
            let big = vec![mk("a", 500, 0.9), mk("b", 900, 0.99)];
            let r = knapsack_optimize(&big, 100, &weights, &no_feedback(), temperature);
            assert!(r.total_tokens <= 100, "overran with only oversized items");

            // Zero-token items: density is value/weight, so weight 0 is the
            // division a density-greedy solver trips over.
            let free = vec![mk("a", 0, 0.9), mk("b", 0, 0.5), mk("c", 50, 0.7)];
            let r = knapsack_optimize(&free, 50, &weights, &no_feedback(), temperature);
            assert!(r.total_tokens <= 50);
            assert!(r.total_relevance.is_finite(), "zero-cost items produced a non-finite score");

            // Non-finite scores from upstream must not poison the result.
            let poisoned = vec![
                mk("nan", 10, f64::NAN),
                mk("inf", 10, f64::INFINITY),
                mk("ok", 10, 0.5),
            ];
            let r = knapsack_optimize(&poisoned, 20, &weights, &no_feedback(), temperature);
            assert!(r.total_tokens <= 20, "overran the budget on non-finite scores");
            assert!(
                r.total_relevance.is_finite(),
                "a NaN or infinite input score reached the reported relevance"
            );
        }
    }

    /// Deterministic LCG so a failure is reproducible from the seed alone.
    fn lcg(state: &mut u64) -> f64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 33) as f64) / ((1u64 << 31) as f64)
    }

    /// Density-greedy alone can be arbitrarily bad for 0/1 knapsack.
    /// A one-token item with slightly higher density can consume just enough
    /// budget to make the true high-value singleton infeasible.  The shipped
    /// large-N fallback therefore must compare against the best singleton.
    #[test]
    fn greedy_fallback_uses_best_feasible_singleton_when_it_dominates() {
        let fragments = vec![
            ContextFragment::new("tiny".into(), "x".into(), 1, "".into()),
            ContextFragment::new("whole-budget".into(), "y".into(), 100, "".into()),
        ];
        let scored = vec![(0usize, 2.0_f64), (1usize, 100.0_f64)];
        let selected = knapsack_greedy(&scored, &fragments, 100);
        assert_eq!(selected, vec![1]);
    }
    /// Exhaustive small instances referee the theorem implemented by the
    /// large-N fallback.  The production path only uses this algorithm when
    /// N > 2000, but the approximation property is size-independent, so small
    /// instances let us compare against the true optimum cheaply.
    #[test]
    fn greedy_fallback_stays_above_half_of_bruteforce_optimum() {
        let mut seed = 0xA55_u64;

        for case in 0..80 {
            let n = 5 + (case % 7) as usize;
            let mut fragments = Vec::with_capacity(n);
            let mut scored = Vec::with_capacity(n);
            for i in 0..n {
                let cost = 1 + (lcg(&mut seed) * 99.0) as u32;
                let value = 0.01 + lcg(&mut seed) * 1.99;
                fragments.push(ContextFragment::new(
                    format!("bf-{case:02}-{i:02}"),
                    "x".into(),
                    cost,
                    "".into(),
                ));
                scored.push((i, value));
            }
            let total: u32 = fragments.iter().map(|f| f.token_count).sum();
            let budget = (1 + (lcg(&mut seed) * total.max(1) as f64) as u32)
                .min(total.max(1));

            let selected = knapsack_greedy(&scored, &fragments, budget);
            let got: f64 = selected
                .iter()
                .map(|&idx| scored[idx].1)
                .sum();

            let mut optimum = 0.0_f64;
            for mask in 0usize..(1usize << n) {
                let mut cost = 0u32;
                let mut value = 0.0_f64;
                for (idx, &(_, item_value)) in scored.iter().enumerate() {
                    if mask & (1usize << idx) != 0 {
                        cost = cost.saturating_add(fragments[idx].token_count);
                        value += item_value;
                    }
                }
                if cost <= budget {
                    optimum = optimum.max(value);
                }
            }

            if optimum > 0.0 {
                assert!(
                    got + 1e-12 >= 0.5 * optimum,
                    "case {case}: fallback={got:.8}, optimum={optimum:.8}, ratio={:.6}",
                    got / optimum
                );
            }
        }
    }

    /// The soft bisection is a heuristic. For this regression test we cap the
    /// budget below 2000 tokens so the hard-DP granularity is exactly one token;
    /// that makes the low-temperature path a genuine exact referee rather than
    /// a quantized approximation.
    ///
    /// Three properties, in increasing order of how much a violation would cost:
    ///   1. neither path may exceed the token budget -- overrunning it is what
    ///      blows a context window;
    ///   2. the DP must dominate, since it is the optimum by construction;
    ///   3. the heuristic must stay within the Dantzig-style 1/2 that CLAUDE.md
    ///      claims for a modular objective (explicitly *not* 1 - 1/e).
    #[test]
    fn soft_bisection_is_feasible_and_within_the_claimed_half_of_optimal() {
        let weights = ScoringWeights::default();
        let mut seed = 0x5EED_1234_u64;
        let mut worst_ratio = f64::INFINITY;

        for case in 0..60 {
            let n = 6 + (case % 9);
            let fragments: Vec<ContextFragment> = (0..n)
                .map(|k| {
                    // Mixed magnitudes on purpose. The first version of this
                    // generator drew 20..420 uniformly and never produced the
                    // shape that breaks feasibility: several very small items
                    // beside one large one, where the soft relaxation prices the
                    // set under budget while the true cost is over it.
                    let tokens = if lcg(&mut seed) < 0.4 {
                        1 + (lcg(&mut seed) * 5.0) as u32
                    } else {
                        20 + (lcg(&mut seed) * 400.0) as u32
                    };
                    let mut f = ContextFragment::new(
                        format!("f{k:03}"),
                        "x".repeat(8),
                        tokens,
                        "".into(),
                    );
                    f.recency_score = lcg(&mut seed);
                    f.frequency_score = lcg(&mut seed);
                    f.semantic_score = lcg(&mut seed);
                    f.entropy_score = lcg(&mut seed);
                    f
                })
                .collect();

            let total: u32 = fragments.iter().map(|f| f.token_count).sum();
            // A budget that binds: too large and every instance is trivial.
            let budget =
                ((total as f64 * (0.25 + 0.4 * lcg(&mut seed))) as u32).min(1999);
            if budget == 0 {
                continue;
            }

            let exact = knapsack_optimize(&fragments, budget, &weights, &no_feedback(), 0.0);
            let soft = knapsack_optimize(&fragments, budget, &weights, &no_feedback(), 0.5);

            assert!(
                exact.total_tokens <= budget,
                "case {case}: exact DP overran the budget ({} > {budget})",
                exact.total_tokens
            );
            assert!(
                soft.total_tokens <= budget,
                "case {case}: soft bisection overran the budget ({} > {budget})",
                soft.total_tokens
            );
            assert!(
                exact.total_relevance >= soft.total_relevance - 1e-9,
                "case {case}: the exact DP is optimal by construction, so it                  cannot score below the heuristic ({} < {})",
                exact.total_relevance,
                soft.total_relevance
            );

            if exact.total_relevance > 1e-9 {
                let ratio = soft.total_relevance / exact.total_relevance;
                worst_ratio = worst_ratio.min(ratio);
                assert!(
                    ratio >= 0.5 - 1e-9,
                    "case {case}: heuristic scored {ratio:.4} of optimal, below                      the Dantzig-style 1/2 claimed for a modular objective"
                );
            }
        }

        assert!(worst_ratio.is_finite(), "no binding instance was generated");
    }

    use super::*;
    use crate::fragment::ContextFragment;

    fn no_feedback() -> HashMap<String, f64> {
        HashMap::new()
    }


    /// Selection must not depend on the order the caller supplied fragments in.
    ///
    /// The selection sorts compared a float score with no secondary key, so
    /// equally-scored fragments were left in whatever relative order the sort
    /// happened to produce from the incoming sequence. That makes the result a
    /// function of input order, and input order is not a constant: upstream
    /// assembles candidates through maps and merges whose iteration order Rust
    /// seeds per process. `scripts/onboarding_self_dogfood.py` observed the
    /// consequence -- total_tokens_saved 85459 against 85453 for one
    /// repository, one budget and one code path. Six tokens is one boundary
    /// fragment changing sides.
    ///
    /// Every fragment here scores and costs identically, so the budget boundary
    /// is decided purely by the tie-break. Breaking on `fragment_id` rather than
    /// on position makes the outcome invariant to permutation, which is the
    /// property that actually holds across processes.
    #[test]
    fn selection_is_invariant_to_input_order_when_scores_tie() {
        let mk = |id: usize| {
            let mut f = ContextFragment::new(
                format!("frag-{id:02}"),
                "identical content".into(),
                100,
                "".into(),
            );
            // Identical on every scoring axis: guarantees an exact tie.
            f.recency_score = 0.5;
            f.frequency_score = 0.5;
            f.semantic_score = 0.5;
            f.entropy_score = 0.5;
            f
        };

        let weights = ScoringWeights::default();
        let budget = 1000; // exactly ten of twenty-four fragments fit

        // Soft bisection only. The exact DP below 0.05 reconstructs its
        // selection by walking the table, so among equal-value items it keeps
        // whichever the table reached first -- a positional choice this fix
        // does not touch and cannot claim. Asserting invariance there would be
        // asserting a property the code does not have.
        for temperature in [0.5_f64] {
            let ascending: Vec<ContextFragment> = (0..24).map(mk).collect();
            let baseline = knapsack_optimize(
                &ascending,
                budget,
                &weights,
                &no_feedback(),
                temperature,
            );
            let mut expected: Vec<String> = baseline
                .selected_indices
                .iter()
                .map(|&i| ascending[i].fragment_id.clone())
                .collect();
            expected.sort();
            assert_eq!(expected.len(), 10, "budget must bind at ten fragments");

            // Same set of fragments, different orders. A deterministic selector
            // must choose the same fragments every time.
            let permutations: [Vec<usize>; 3] = [
                (0..24).rev().collect(),
                (0..24).map(|i| (i * 7) % 24).collect(),
                (0..24).map(|i| (i * 5 + 3) % 24).collect(),
            ];
            for perm in permutations {
                let shuffled: Vec<ContextFragment> = perm.iter().map(|&i| mk(i)).collect();
                let got = knapsack_optimize(
                    &shuffled,
                    budget,
                    &weights,
                    &no_feedback(),
                    temperature,
                );
                let mut ids: Vec<String> = got
                    .selected_indices
                    .iter()
                    .map(|&i| shuffled[i].fragment_id.clone())
                    .collect();
                ids.sort();
                assert_eq!(
                    ids, expected,
                    "input order changed the selection (temperature {temperature})"
                );
                assert_eq!(got.total_tokens, baseline.total_tokens);
            }
        }
    }

    #[test]
    fn test_knapsack_selects_optimal() {
        let fragments = vec![
            {
                let mut f = ContextFragment::new("a".into(), "hi val small".into(), 100, "".into());
                f.recency_score = 1.0;
                f.entropy_score = 0.9;
                f
            },
            {
                let mut f = ContextFragment::new("b".into(), "lo val large".into(), 900, "".into());
                f.recency_score = 0.1;
                f.entropy_score = 0.1;
                f
            },
            {
                let mut f = ContextFragment::new("c".into(), "med val med".into(), 400, "".into());
                f.recency_score = 0.7;
                f.entropy_score = 0.6;
                f
            },
        ];
        // Hard path (τ=0): exact DP
        let result = knapsack_optimize(
            &fragments,
            500,
            &ScoringWeights::default(),
            &no_feedback(),
            0.0,
        );
        let ids: Vec<&str> = result
            .selected_indices
            .iter()
            .map(|&i| fragments[i].fragment_id.as_str())
            .collect();
        assert!(ids.contains(&"a"), "Should select high-value 'a'");
        assert!(!ids.contains(&"b"), "Should not select low-value 'b'");
        assert!(result.total_tokens <= 500);
    }

    #[test]
    fn test_soft_bisection_selects_optimal() {
        let fragments = vec![
            {
                let mut f = ContextFragment::new("a".into(), "hi val small".into(), 100, "".into());
                f.recency_score = 1.0;
                f.entropy_score = 0.9;
                f
            },
            {
                let mut f = ContextFragment::new("b".into(), "lo val large".into(), 900, "".into());
                f.recency_score = 0.1;
                f.entropy_score = 0.1;
                f
            },
            {
                let mut f = ContextFragment::new("c".into(), "med val med".into(), 400, "".into());
                f.recency_score = 0.7;
                f.entropy_score = 0.6;
                f
            },
        ];
        // Soft path (τ=0.1): bisection — should still prefer 'a' and 'c' over 'b'
        let result = knapsack_optimize(
            &fragments,
            500,
            &ScoringWeights::default(),
            &no_feedback(),
            0.1,
        );
        let ids: Vec<&str> = result
            .selected_indices
            .iter()
            .map(|&i| fragments[i].fragment_id.as_str())
            .collect();
        assert!(
            ids.contains(&"a"),
            "Soft bisection should select high-value 'a'"
        );
        assert!(
            !ids.contains(&"b"),
            "Soft bisection should exclude low-value 'b'"
        );
        assert!(result.total_tokens <= 500);
        assert_eq!(result._method, "soft_bisection");
    }

    #[test]
    fn test_small_fragments_not_penalized() {
        let fragments = vec![
            {
                let mut f = ContextFragment::new("small".into(), "tiny".into(), 10, "".into());
                f.recency_score = 1.0;
                f.entropy_score = 0.9;
                f
            },
            {
                let mut f =
                    ContextFragment::new("big".into(), "large content here".into(), 500, "".into());
                f.recency_score = 0.8;
                f.entropy_score = 0.7;
                f
            },
        ];
        let result = knapsack_optimize(
            &fragments,
            600,
            &ScoringWeights::default(),
            &no_feedback(),
            0.0,
        );
        let ids: Vec<&str> = result
            .selected_indices
            .iter()
            .map(|&i| fragments[i].fragment_id.as_str())
            .collect();
        assert!(
            ids.contains(&"small"),
            "Small fragment should be included as free item"
        );
        assert!(ids.contains(&"big"));
    }

    #[test]
    fn test_feedback_affects_selection() {
        let fragments = vec![
            {
                let mut f =
                    ContextFragment::new("good".into(), "useful code".into(), 200, "".into());
                f.recency_score = 0.5;
                f.entropy_score = 0.5;
                f
            },
            {
                let mut f =
                    ContextFragment::new("bad".into(), "unhelpful code".into(), 200, "".into());
                f.recency_score = 0.5;
                f.entropy_score = 0.5;
                f
            },
        ];
        let mut feedback = HashMap::new();
        feedback.insert("good".to_string(), 1.8);
        feedback.insert("bad".to_string(), 0.5);

        // Test both paths: hard DP
        let result = knapsack_optimize(&fragments, 250, &ScoringWeights::default(), &feedback, 0.0);
        let ids: Vec<&str> = result
            .selected_indices
            .iter()
            .map(|&i| fragments[i].fragment_id.as_str())
            .collect();
        assert!(
            ids.contains(&"good"),
            "DP: feedback-boosted fragment should win"
        );
        assert!(!ids.contains(&"bad"));

        // Soft bisection
        let result2 =
            knapsack_optimize(&fragments, 250, &ScoringWeights::default(), &feedback, 0.5);
        let ids2: Vec<&str> = result2
            .selected_indices
            .iter()
            .map(|&i| fragments[i].fragment_id.as_str())
            .collect();
        assert!(
            ids2.contains(&"good"),
            "Soft: feedback-boosted fragment should win"
        );
        assert!(!ids2.contains(&"bad"));
    }

    #[test]
    fn test_soft_bisection_respects_budget() {
        // Large N, various token counts: bisection must never exceed budget.
        let mut fragments = Vec::new();
        for i in 0..50 {
            let mut f = ContextFragment::new(
                format!("f{}", i),
                format!("content {}", i),
                100 + i as u32 * 7,
                "".into(),
            );
            f.recency_score = (i as f64) / 50.0;
            f.entropy_score = 0.5;
            fragments.push(f);
        }
        let budget = 1500u32;
        let result = knapsack_optimize(
            &fragments,
            budget,
            &ScoringWeights::default(),
            &no_feedback(),
            1.0,
        );
        assert!(
            result.total_tokens <= budget,
            "Soft bisection exceeded budget: {} > {}",
            result.total_tokens,
            budget
        );
    }

    #[test]
    fn method_label_does_not_call_quantized_dp_exact() {
        let weights = ScoringWeights::default();
        let mut items = Vec::new();
        for i in 0..4 {
            let mut f = ContextFragment::new(format!("q{i}"), "x".into(), 701, "".into());
            f.recency_score = 0.8 - i as f64 * 0.05;
            f.frequency_score = f.recency_score;
            f.semantic_score = f.recency_score;
            f.entropy_score = f.recency_score;
            items.push(f);
        }
        let result = knapsack_optimize(&items, 2500, &weights, &no_feedback(), 0.0);
        assert_eq!(result._method, "quantized_dp");
        assert!(result.total_tokens <= 2500);

        let exact_budget = knapsack_optimize(&items, 1500, &weights, &no_feedback(), 0.0);
        assert_eq!(exact_budget._method, "exact_dp");
        assert!(exact_budget.total_tokens <= 1500);
    }
    #[test]
    fn test_quantized_dp_respects_real_token_budget() {
        let fragments = vec![
            ContextFragment::new("a".into(), "a".into(), 1001, "".into()),
            ContextFragment::new("b".into(), "b".into(), 1001, "".into()),
        ];
        let selected = knapsack_dp(&[(0, 1.0), (1, 0.9)], &fragments, 2000);
        let real_tokens: u32 = selected
            .iter()
            .map(|&index| fragments[index].token_count)
            .sum();

        assert!(real_tokens <= 2000, "selected {real_tokens} real tokens");
    }

    #[test]
    fn test_free_items_cannot_exceed_budget() {
        let fragments: Vec<ContextFragment> = (0..2000)
            .map(|i| ContextFragment::new(format!("f{i}"), "x".into(), 2, "".into()))
            .collect();
        let scored: Vec<(usize, f64)> = (0..2000).map(|i| (i, 1.0)).collect();
        let selected = knapsack_dp(&scored, &fragments, 3999);
        let real_tokens: u32 = selected
            .iter()
            .map(|&index| fragments[index].token_count)
            .sum();
        assert!(real_tokens <= 3999, "selected {real_tokens} real tokens");
        assert_eq!(real_tokens, 3998);

        // Mixed: over-budget free items must not starve higher-density ones.
        let mut fragments = fragments;
        fragments[1999].token_count = 1;
        let mut scored = scored;
        scored[1999].1 = 5.0;
        let selected = knapsack_dp(&scored, &fragments, 3998);
        assert!(selected.contains(&1999));
        let real_tokens: u32 = selected.iter().map(|&i| fragments[i].token_count).sum();
        assert!(real_tokens <= 3998);
    }

    #[test]
    fn test_temperature_transition() {
        // At very low temperature, soft bisection should approximate hard greedy.
        let fragments = vec![
            {
                let mut f = ContextFragment::new("best".into(), "best".into(), 100, "".into());
                f.recency_score = 1.0;
                f.entropy_score = 1.0;
                f
            },
            {
                let mut f = ContextFragment::new("worst".into(), "worst".into(), 100, "".into());
                f.recency_score = 0.01;
                f.entropy_score = 0.01;
                f
            },
        ];
        // Budget only fits one. At low τ, soft bisection → hard threshold.
        let result = knapsack_optimize(
            &fragments,
            150,
            &ScoringWeights::default(),
            &no_feedback(),
            0.05,
        );
        let ids: Vec<&str> = result
            .selected_indices
            .iter()
            .map(|&i| fragments[i].fragment_id.as_str())
            .collect();
        assert!(
            ids.contains(&"best"),
            "Low-τ soft bisection should pick the best fragment"
        );
    }

    /// The dual certificate decomposition is an algebraic identity, not an
    /// approximation. For any soft-bisection result:
    ///
    ///   rounding_loss + constraint_slack + relaxation_entropy = dual_gap
    ///
    /// This test verifies the identity on randomised instances with mixed
    /// fragment sizes and temperatures, catching any numerical drift.
    #[test]
    fn dual_certificate_decomposition_is_exact() {
        let weights = ScoringWeights::default();
        let mut seed = 0xDCE7_C0DE_u64;

        for case in 0..40 {
            let n = 5 + (case % 8);
            let fragments: Vec<ContextFragment> = (0..n)
                .map(|k| {
                    let tokens = if lcg(&mut seed) < 0.3 {
                        1 + (lcg(&mut seed) * 8.0) as u32
                    } else {
                        30 + (lcg(&mut seed) * 500.0) as u32
                    };
                    let mut f = ContextFragment::new(
                        format!("f{k:03}"),
                        "x".repeat(8),
                        tokens,
                        "".into(),
                    );
                    f.recency_score = lcg(&mut seed);
                    f.frequency_score = lcg(&mut seed);
                    f.semantic_score = lcg(&mut seed);
                    f.entropy_score = lcg(&mut seed);
                    f
                })
                .collect();

            let total: u32 = fragments.iter().map(|f| f.token_count).sum();
            let budget = (total as f64 * (0.2 + 0.5 * lcg(&mut seed))) as u32;
            if budget == 0 {
                continue;
            }

            let tau = 0.1 + lcg(&mut seed) * 1.5;
            let result = knapsack_optimize(&fragments, budget, &weights, &no_feedback(), tau);

            let cert = &result.dual_certificate;
            let reconstructed = cert.rounding_loss + cert.constraint_slack + cert.relaxation_entropy;

            assert!(
                (reconstructed - result.dual_gap).abs() < 1e-9,
                "case {case}: decomposition {reconstructed:.12} ≠ dual_gap {:.12}\n  \
                 rounding={:.6} slack={:.6} entropy={:.6}",
                result.dual_gap,
                cert.rounding_loss,
                cert.constraint_slack,
                cert.relaxation_entropy,
            );

            assert!(
                cert.selection_entropy >= 0.0,
                "case {case}: selection entropy must be non-negative, got {}",
                cert.selection_entropy
            );
            // rounding_loss can be negative: the hard greedy fill can beat the
            // soft relaxation when it grabs a high-score item the relaxation
            // assigned moderate probability.  The identity still holds.
            assert!(
                cert.relaxation_entropy >= -1e-9,
                "case {case}: relaxation entropy must be non-negative, got {}",
                cert.relaxation_entropy
            );
        }
    }

    /// The certificate is zero when every fragment fits (λ* = 0, no constraint
    /// is binding, and the dual gap vanishes).
    #[test]
    fn dual_certificate_is_zero_when_everything_fits() {
        let mk = |id: &str, tokens: u32| {
            let mut f = ContextFragment::new(id.into(), "c".into(), tokens, "".into());
            f.recency_score = 0.8;
            f.frequency_score = 0.5;
            f.semantic_score = 0.6;
            f.entropy_score = 0.7;
            f
        };
        let items = vec![mk("a", 100), mk("b", 100), mk("c", 100)];
        let result = knapsack_optimize(&items, 500, &ScoringWeights::default(), &no_feedback(), 0.5);

        assert_eq!(result.dual_gap, 0.0);
        assert_eq!(result.dual_certificate.rounding_loss, 0.0);
        assert_eq!(result.dual_certificate.constraint_slack, 0.0);
        assert_eq!(result.dual_certificate.relaxation_entropy, 0.0);
        assert_eq!(result.dual_certificate.selection_entropy, 0.0);
        assert_eq!(result.dual_certificate.quality_grade, "A");
        assert_eq!(result.dual_certificate.budget_pressure, "optimal");
        assert_eq!(result.dual_certificate.temperature_signal, "calibrated");
    }

    /// Derived signals respond correctly to known regimes: tight budget →
    /// "expand" pressure, high temperature → "lower" signal, large gap → grade < A.
    #[test]
    fn derived_signals_match_expected_regimes() {
        let mk = |id: &str, tokens: u32, sem: f64| {
            let mut f = ContextFragment::new(id.into(), "x".repeat(8), tokens, "".into());
            f.recency_score = 0.5;
            f.frequency_score = 0.5;
            f.semantic_score = sem;
            f.entropy_score = 0.5;
            f
        };

        // Tight budget: 10 high-value fragments competing for 20% of capacity.
        let tight: Vec<ContextFragment> = (0..10)
            .map(|k| mk(&format!("t{k}"), 100, 0.3 + (k as f64) * 0.07))
            .collect();
        let r_tight = knapsack_optimize(
            &tight, 200, &ScoringWeights::default(), &no_feedback(), 0.5,
        );
        assert!(
            r_tight.dual_certificate.quality_grade != "A",
            "tight budget should not grade A (gap_ratio should be > 1%)",
        );

        // High temperature: same fragments but τ = 2.0 maximises entropy.
        let r_hot = knapsack_optimize(
            &tight, 200, &ScoringWeights::default(), &no_feedback(), 2.0,
        );
        assert_eq!(
            r_hot.dual_certificate.temperature_signal, "lower",
            "very high τ should signal 'lower'",
        );
    }
}
