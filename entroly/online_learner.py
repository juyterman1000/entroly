"""
Online Bayesian PRISM — Live Weight Adaptation
================================================

Closes the learning loop so the running engine improves with every call,
not just on restart.

Mathematical foundation:

  PRISM 5D weights live on the 4-simplex (must be non-negative, sum ~1).
  The natural Bayesian prior over a simplex is the Dirichlet distribution:

    w ~ Dir(α₁, α₂, α₃, α₄, α₅)

  where αᵢ = prior_strength × archetype_weight_i.

  After each optimize_context() call, we observe an implicit reward r ∈ [0, 1]
  computed from budget utilization and selection quality. We update:

    αᵢ ← αᵢ + η · r · contribution_i

  where contribution_i measures how much dimension i contributed to the
  current optimization result (proxy for ∂reward/∂wᵢ — a REINFORCE-style
  gradient estimate).

  The posterior mean (used as the weight vector) is:

    E[wᵢ] = αᵢ / Σαⱼ

  This gives us:
    1. Principled exploration (high variance when α is small)
    2. Convergence to optimum (posterior concentrates as evidence grows)
    3. Anchoring to archetype prior (prevents divergence with few observations)
    4. Natural normalization (Dirichlet mean always sums to 1)
    5. Thread-safe (single atomic update per call)

  The learning rate η decays as 1/√n (Robbins-Monro condition):
    η(n) = η₀ / √(n + 1)
  ensuring Ση = ∞ (can reach any optimum) and Ση² < ∞ (converges).

Why this matters:
  Without this, Entroly's weights are frozen at startup. A user working on
  a debugging task gets the same weights as someone doing a refactor.
  With online learning, the engine adapts within minutes to the user's
  actual work pattern — debugging sessions upweight recency+semantic,
  refactoring sessions upweight frequency+entropy, automatically.

Usage:
  learner = OnlinePrism(prior_weights={...})
  # After each optimize_context():
  new_weights = learner.observe(reward, contributions)
  engine.set_weights(*new_weights)
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("entroly.online_learner")

# ── Constants ─────────────────────────────────────────────────────────

WEIGHT_DIMS = ["w_recency", "w_frequency", "w_semantic", "w_entropy"]

# Prior strength: how many "virtual observations" the archetype prior
# is worth. Higher = slower adaptation but more stable.
# 20 means the prior is equivalent to 20 real observations.
DEFAULT_PRIOR_STRENGTH = 20.0

# Base learning rate for Dirichlet updates.
# Decays as η₀/√(n+1) per Robbins-Monro.
DEFAULT_ETA = 1.0

# Minimum observations before applying learned weights.
# Below this, use pure prior (not enough signal).
WARMUP_N = 3

# EMA smoothing for the reward baseline (advantage normalization).
REWARD_EMA_ALPHA = 0.1

# Persistence: save posterior every N observations.
SAVE_INTERVAL = 10


@dataclass
class PrismState:
    """Serializable state of the online PRISM learner."""
    alphas: dict[str, float] = field(default_factory=dict)
    n_observations: int = 0
    reward_ema: float = 0.5
    total_reward: float = 0.0
    best_reward: float = 0.0
    last_updated: float = 0.0


class OnlinePrism:
    """Online Bayesian weight adaptation for PRISM 5D.

    Thread-safe: all updates are protected by a lock.
    The engine calls observe() after each optimize_context().
    """

    def __init__(
        self,
        prior_weights: dict[str, float] | None = None,
        prior_strength: float = DEFAULT_PRIOR_STRENGTH,
        eta: float = DEFAULT_ETA,
        dims: list[str] | None = None,
        *,
        enable_conformal_shift_reset: bool = False,
        shift_arl_threshold: float = 80.0,
        shift_alpha: float = 0.05,
    ):
        self._dims = dims or WEIGHT_DIMS
        self._eta0 = eta
        self._prior_strength = prior_strength
        self._lock = threading.Lock()

        # Initialize Dirichlet alphas from prior
        pw = prior_weights or {d: 1.0 / len(self._dims) for d in self._dims}
        pw_raw = {d: max(0.01, pw.get(d, 1.0 / len(self._dims))) for d in self._dims}
        pw_sum = sum(pw_raw.values())
        self._base_prior = {d: pw_raw[d] / pw_sum for d in self._dims}
        self._alphas = {
            d: prior_strength * pw.get(d, 0.25)
            for d in self._dims
        }

        self._n = 0
        self._local_step = 0
        self._reward_ema = 0.5
        self._total_reward = 0.0
        self._best_reward = 0.0
        self._last_weights: dict[str, float] = {}
        self._verified_learner: Any = None
        self._prev_verified_learner: Any = None
        self._shift_detector: Any = None
        self._shift_resets = 0
        self._last_shift_step = 0

        if enable_conformal_shift_reset:
            self.enable_shift_detector(
                arl_threshold=shift_arl_threshold,
                alpha=shift_alpha,
            )

        logger.debug(
            "OnlinePrism initialized: dims=%s, prior_strength=%.1f, "
            "initial_weights=%s",
            self._dims, prior_strength, self.weights(),
        )

    def enable_shift_detector(
        self,
        *,
        arl_threshold: float = 80.0,
        alpha: float = 0.05,
        calibrator: Any = None,
        seed: int = 20260901,
    ) -> None:
        """Enable distribution-free conformal e-detector / e-process shift resets."""
        from .e_value import RestartedConformalChangeDetector

        with self._lock:
            self._shift_detector = RestartedConformalChangeDetector(
                alpha=alpha,
                arl_threshold=arl_threshold,
                direction="lower",
                calibrator=calibrator,
                seed=seed,
            )

    # ── Public API ─────────────────────────────────────────────────

    def weights(self) -> dict[str, float]:
        """Current posterior mean (Dirichlet mean = α_i / Σα, or certified mirror learner)."""
        with self._lock:
            if self._verified_learner is not None:
                return dict(zip(self._dims, self._verified_learner.weights))
            total = sum(self._alphas.values())
            if total <= 0:
                return {d: 1.0 / len(self._dims) for d in self._dims}
            return {d: self._alphas[d] / total for d in self._dims}

    def promote_verified_operator(self, operator_spec: Any) -> None:
        """Promote a Theorem-B-verified ``BregmanOperatorSpec`` into live execution."""
        from .verified_meta_optimizer import ArchitectureSpec, TotalSimplexLearner, verify_operator_totality

        cur = self.weights()
        init_tuple = tuple(max(0.02, cur[d]) for d in self._dims)
        s = sum(init_tuple)
        init_tuple = tuple(v / s for v in init_tuple)
        arch = ArchitectureSpec(init_weights=init_tuple, operator=operator_spec)
        rep = verify_operator_totality(arch)
        if not rep.passed:
            raise ValueError(f"operator failed Theorem-B totality check: {rep.reason}")
        with self._lock:
            self._prev_verified_learner = self._verified_learner
            self._verified_learner = TotalSimplexLearner(operator_spec, init_tuple)

    def rollback_verified_operator(self) -> None:
        """Revert to the prior operator (or legacy Dirichlet learner)."""
        with self._lock:
            self._verified_learner = self._prev_verified_learner
            self._prev_verified_learner = None

    def weights_tuple(self) -> tuple[float, ...]:
        """Weights as a tuple in dim order (for engine.set_weights())."""
        w = self.weights()
        return tuple(w[d] for d in self._dims)

    def propose_weights(self) -> dict[str, float]:
        """Return candidate weights based on the current posterior for shadow evaluation."""
        return self.weights()

    def accept_promotion(self, weights: dict[str, float]) -> None:
        """Called when a shadow policy is promoted to live."""
        with self._lock:
            # Re-center prior around the promoted weights (keeping strength)
            total = sum(self._alphas.values())
            self._last_weights = dict(self._alphas)  # save for rollback
            for d in self._dims:
                self._alphas[d] = total * weights.get(d, 1.0 / len(self._dims))
            logger.info("OnlinePrism: Accepted promotion of shadow weights.")

    def rollback(self) -> None:
        """Rollback to the previous live weights."""
        with self._lock:
            if self._last_weights:
                self._alphas = dict(self._last_weights)
                self._last_weights.clear()
                logger.warning("OnlinePrism: Rolled back weights.")

    def observe(
        self,
        reward: float,
        contributions: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Observe the outcome of an optimize_context() call.

        Args:
            reward: Implicit reward ∈ [0, 1] from the optimization.
                    Computed from budget utilization, selection quality, etc.
            contributions: Per-dimension contribution to the result.
                          If None, uniform attribution is used.

        Returns:
            Updated weight dict (posterior mean).
        """
        reward = max(0.0, min(1.0, reward))

        with self._lock:
            self._n += 1
            self._local_step += 1
            n = self._n

            if self._shift_detector is not None:
                det_rec = self._shift_detector.update(reward)
                if det_rec.arl_detected or det_rec.pfa_rejected:
                    cur_total = sum(self._alphas.values())
                    cur_mean = (
                        {d: self._alphas[d] / cur_total for d in self._dims}
                        if cur_total > 0
                        else dict(self._base_prior)
                    )
                    blended = {
                        d: 0.5 * cur_mean[d] + 0.5 * self._base_prior[d]
                        for d in self._dims
                    }
                    temper_strength = max(4.0, 0.35 * self._prior_strength)
                    self._alphas = {
                        d: max(0.1, temper_strength * blended[d])
                        for d in self._dims
                    }
                    if self._verified_learner is not None:
                        from .verified_meta_optimizer import TotalSimplexLearner

                        cur_v = self._verified_learner.weights
                        blend_t = tuple(
                            0.5 * cur_v[i] + 0.5 * self._base_prior[d]
                            for i, d in enumerate(self._dims)
                        )
                        bs = sum(blend_t)
                        self._verified_learner = TotalSimplexLearner(
                            self._verified_learner.spec,
                            tuple(v / bs for v in blend_t),
                        )
                    self._local_step = 1
                    self._reward_ema = reward
                    self._shift_resets += 1
                    self._last_shift_step = n
                    self._shift_detector.reset()

            # Advantage: reward relative to baseline (REINFORCE-style)
            advantage = reward - self._reward_ema
            self._reward_ema = (
                REWARD_EMA_ALPHA * reward
                + (1 - REWARD_EMA_ALPHA) * self._reward_ema
            )

            self._total_reward += reward
            self._best_reward = max(self._best_reward, reward)

            # Learning rate decay: η = η₀ / √(local_step + 1)
            eta = self._eta0 / math.sqrt(self._local_step + 1)

            # Default contributions: uniform
            if contributions is None:
                contributions = {d: 1.0 / len(self._dims) for d in self._dims}

            if self._verified_learner is not None:
                c_vec = [contributions.get(d, 0.0) for d in self._dims]
                updated = self._verified_learner.step(reward, c_vec)
                self._last_weights = dict(zip(self._dims, updated))
                return dict(self._last_weights)

            # Dirichlet update: α_i += η · advantage · contribution_i
            # Positive advantage → reinforce current pattern
            # Negative advantage → weaken current pattern
            for d in self._dims:
                c = contributions.get(d, 0.0)
                delta = eta * advantage * c

                # Only apply positive updates to alphas (Dirichlet params must be > 0)
                # For negative advantage, we reduce alpha but floor at 0.1
                # to prevent any dimension from going to zero.
                self._alphas[d] = max(0.1, self._alphas[d] + delta)

            # Compute posterior mean
            total = sum(self._alphas.values())
            self._last_weights = {
                d: self._alphas[d] / total for d in self._dims
            }

        if n <= 5 or n % 10 == 0:
            logger.debug(
                "OnlinePrism: n=%d, reward=%.3f, adv=%.3f, eta=%.4f, "
                "weights=%s",
                n, reward, advantage, eta,
                {d: f"{v:.3f}" for d, v in self._last_weights.items()},
            )

        return dict(self._last_weights)

    def reset_to_prior(self, prior_weights: dict[str, float],
                       prior_strength: float = DEFAULT_PRIOR_STRENGTH) -> None:
        """Reset to a new prior (e.g., on archetype change)."""
        with self._lock:
            self._prior_strength = prior_strength
            pw_raw = {d: max(0.01, prior_weights.get(d, 0.25)) for d in self._dims}
            pw_sum = sum(pw_raw.values())
            self._base_prior = {d: pw_raw[d] / pw_sum for d in self._dims}
            self._alphas = {
                d: prior_strength * prior_weights.get(d, 0.25)
                for d in self._dims
            }
            self._n = 0
            self._local_step = 0
            self._reward_ema = 0.5
            if self._shift_detector is not None:
                self._shift_detector.reset()

    def state(self) -> PrismState:
        """Export serializable state."""
        with self._lock:
            return PrismState(
                alphas=dict(self._alphas),
                n_observations=self._n,
                reward_ema=self._reward_ema,
                total_reward=self._total_reward,
                best_reward=self._best_reward,
                last_updated=time.time(),
            )

    def load_state(self, state: PrismState) -> None:
        """Restore from serialized state."""
        with self._lock:
            self._alphas = dict(state.alphas)
            self._n = state.n_observations
            self._local_step = state.n_observations
            self._reward_ema = state.reward_ema
            self._total_reward = state.total_reward
            self._best_reward = state.best_reward

    def stats(self) -> dict[str, Any]:
        """Dashboard-friendly stats."""
        w = self.weights()
        with self._lock:
            return {
                "weights": {d: round(v, 4) for d, v in w.items()},
                "alphas": {d: round(v, 2) for d, v in self._alphas.items()},
                "n_observations": self._n,
                "reward_ema": round(self._reward_ema, 4),
                "avg_reward": round(
                    self._total_reward / max(self._n, 1), 4
                ),
                "best_reward": round(self._best_reward, 4),
                "learning_rate": round(
                    self._eta0 / math.sqrt(self._local_step + 1), 6
                ),
                "shift_resets": self._shift_resets,
                "last_shift_step": self._last_shift_step,
                "phase": (
                    "warmup" if self._n < WARMUP_N
                    else "learning" if self._n < 100
                    else "converged"
                ),
            }


# ── Implicit Reward Computation ───────────────────────────────────────

def compute_implicit_reward(
    selected_count: int,
    total_fragments: int,
    tokens_used: int,
    token_budget: int,
    query_present: bool = True,
) -> float:
    """Compute an implicit reward from optimization outcomes.

    Reward components:
      1. Budget utilization (0-1): How well we used the budget.
         Sweet spot is 70-95% utilization (underfilling wastes opportunity,
         overfilling means we're not selective enough).

      2. Selectivity (0-1): Fraction of fragments selected.
         Lower is better — it means we're being discriminating.
         Optimal range: 20-60% of fragments selected.

      3. Query bonus: Small bonus when a query is provided
         (task-specific optimization is more valuable than generic).

    Combined via geometric mean for multiplicative interaction.
    """
    if total_fragments == 0 or token_budget == 0:
        return 0.5  # Neutral — can't assess

    # 1. Budget utilization: bell curve peaking at 85%
    utilization = tokens_used / token_budget
    # Gaussian centered at 0.85 with σ=0.2
    util_reward = math.exp(-((utilization - 0.85) ** 2) / (2 * 0.2 ** 2))

    # 2. Selectivity: sigmoid favoring 30-50% selection rate
    select_rate = selected_count / max(total_fragments, 1)
    # Optimal at ~40% selection, penalize extremes
    select_reward = math.exp(-((select_rate - 0.40) ** 2) / (2 * 0.15 ** 2))

    # 3. Query bonus
    query_bonus = 1.05 if query_present else 1.0

    # Geometric mean (multiplicative interaction)
    reward = (util_reward * select_reward) ** 0.5 * query_bonus
    return max(0.0, min(1.0, reward))


def compute_contributions(
    selected_fragments: list[dict],
    total_fragments: int,
) -> dict[str, float]:
    """Estimate per-dimension contribution to the optimization result.

    This is a REINFORCE-style gradient estimate: for each dimension,
    we measure how correlated that dimension's score was with selection.

    Higher correlation → that dimension contributed more → update it more.
    """
    if not selected_fragments or total_fragments == 0:
        return {d: 0.25 for d in WEIGHT_DIMS}

    # Aggregate per-dimension scores of selected fragments
    dim_scores = {d: 0.0 for d in WEIGHT_DIMS}
    n = len(selected_fragments)

    for frag in selected_fragments:
        # Map fragment properties to dimensions
        dim_scores["w_recency"] += frag.get("recency_score", 0.5)
        dim_scores["w_frequency"] += frag.get("frequency_score", 0.5)
        dim_scores["w_semantic"] += frag.get("semantic_score", 0.5)
        dim_scores["w_entropy"] += frag.get("entropy_score", 0.5)

    # Normalize to [0, 1] per dimension
    for d in WEIGHT_DIMS:
        dim_scores[d] = dim_scores[d] / max(n, 1)

    # Normalize to sum=1 (contribution is a distribution)
    total = sum(dim_scores.values())
    if total > 0:
        dim_scores = {d: v / total for d, v in dim_scores.items()}

    return dim_scores
