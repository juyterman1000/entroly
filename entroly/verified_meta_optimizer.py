"""Verified Meta-Optimization (`VMO-2`) — Mathematical Foundations of Recursive Intelligence.

Implements the five modular theorems of MFRI v2 over a total, bounded-spectrum
simplex learning DSL:

- **Theorem A (`evaluate_architecture_episode`, `TaskRegimeFamily`):**
  Separates adaptation observations from disjoint held-out evaluation queries to
  compute the 4D learning-capacity vector
  ``G = [G_early, G_total, G_late, G_transfer]`` in ``[0, 1]^4`` and evaluates
  the time-invariant polytopic minimax objective
  ``J_poly(A) = min_{r in 1..R} E_{Q_r}[U(A, tau)]``.
- **Theorem B (`BregmanOperatorSpec`, `TotalSimplexLearner`, `verify_operator_totality`):**
  Enforces bounded update norms ``||u||_2 <= U_max``, uniform spectral bounds
  ``d_min I <= D <= d_max I``, bounded step ``0 <= eta <= eta_max``, bounded
  retention ``0 <= gamma <= 1 - gamma_min``, zero-sum dual gauge projection
  ``Pi_0``, and strict interior simplex floor ``theta_i >= eps_min > 0``.
- **Theorem C (`ImmutableVerifierV0` paired barrier processes):**
  Tests exact linear paired barrier margins
  ``b_{t,j,i} = (c_j(A'_t) - c_j^min) - (1 - kappa_j)(c_j(A_{t-1}) - c_j^min)``
  via ONS predictable-betting e-processes with disjoint budgets
  ``delta_{t,j}^{barrier}``, certifying simultaneous exponential margin control
  and strict floor forward invariance across generations.
- **Theorem D & Unified Theorem 1* (`ImmutableVerifierV0.certify`):**
  Strictly isolates Stage-1 exploration (`G_t`) from Stage-2 independent
  confirmation (`H_{t,n}`), testing ``J_poly(A'_t) > J_poly(A_{t-1})`` via
  Berger's intersection-union principle across ``R`` ONS `BettingEProcess`
  streams without a ``1 / R`` Bonferroni penalty, under summable error spending
  ``delta_t = 6 * delta / (pi^2 * t^2)``.
- **Theorem E (`resolution_horizon`, `classify_stagnation`):**
  Quantifies the confirmation sample-complexity resolution wall
  ``Theta(sqrt(ln(t / delta) / N_max))`` and classifies stagnation regimes.

Supports both **Mode 1** (`mode="operator"`, freezing `theta_0` and `M`) and
**Mode 2** (`mode="architecture"`, evaluating full `(theta_0, L, M)` tuples).
No network calls and no external ML dependencies are used.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass, field
from typing import Callable, Literal, Sequence

from .e_value import BettingEProcess

SignalOp = Literal["raw_reinforce", "natural_score", "momentum_score", "optimistic_score"]
PrecondOp = Literal["identity", "adagrad_rms", "fisher_clamped"]
StepOp = Literal["robbins_monro", "constant_floor", "surprise_adaptive"]
PlasticityOp = Literal["none", "fixed_decay", "surprise_homeostasis"]
PromotionMode = Literal["operator", "architecture"]

SIGNAL_OPS: tuple[SignalOp, ...] = (
    "raw_reinforce",
    "natural_score",
    "momentum_score",
    "optimistic_score",
)
PRECOND_OPS: tuple[PrecondOp, ...] = ("identity", "adagrad_rms", "fisher_clamped")
STEP_OPS: tuple[StepOp, ...] = ("robbins_monro", "constant_floor", "surprise_adaptive")
PLASTICITY_OPS: tuple[PlasticityOp, ...] = ("none", "fixed_decay", "surprise_homeostasis")

# Theorem B structural domain constants
EPS_MIN_SIMPLEX = 0.02
U_MAX_NORM = 2.0
D_MIN_EIG = 0.20
D_MAX_EIG = 5.00
ETA_MAX = 1.50
GAMMA_MIN_SLACK = 0.50  # 0 <= gamma <= 1 - GAMMA_MIN_SLACK = 0.50


def _canonical_sha256(payload: object) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _clip(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _gini_simplex(weights: Sequence[float]) -> float:
    n = len(weights)
    if n <= 1:
        return 0.0
    s = sorted(max(0.0, float(x)) for x in weights)
    total = sum(s)
    if total <= 1e-12:
        return 0.0
    weighted = sum((idx + 1) * val for idx, val in enumerate(s))
    return _clip((2.0 * weighted) / (n * total) - (n + 1.0) / n, 0.0, 1.0)


def _project_zero_sum(vec: Sequence[float]) -> list[float]:
    mean = sum(vec) / len(vec)
    return [v - mean for v in vec]


def _floored_softmax(dual_y: Sequence[float], eps_min: float = EPS_MIN_SIMPLEX) -> list[float]:
    d = len(dual_y)
    if d * eps_min >= 1.0:
        raise ValueError("d * eps_min must be strictly < 1.0")
    max_y = max(dual_y)
    exps = [math.exp(_clip(y - max_y, -60.0, 60.0)) for y in dual_y]
    z = sum(exps)
    scale = 1.0 - d * eps_min
    probs = [eps_min + scale * (e / z) for e in exps]
    # Exact renormalization guard against IEEE-754 rounding drift:
    diff = 1.0 - sum(probs)
    probs[0] += diff
    return probs


# ── Theorem B: Total Bounded-Spectrum Operator DSL ─────────────────────


@dataclass(frozen=True, slots=True)
class BregmanOperatorSpec:
    """Typed operator tuple ``L = (u, D, eta, gamma)`` in ``L_total``."""

    signal_op: SignalOp = "raw_reinforce"
    preconditioner_op: PrecondOp = "identity"
    step_op: StepOp = "robbins_monro"
    plasticity_op: PlasticityOp = "none"
    eta_base: float = 0.80
    eta_floor: float = 0.28

    def validate(self) -> None:
        if self.signal_op not in SIGNAL_OPS:
            raise ValueError(f"invalid signal_op: {self.signal_op!r}")
        if self.preconditioner_op not in PRECOND_OPS:
            raise ValueError(f"invalid preconditioner_op: {self.preconditioner_op!r}")
        if self.step_op not in STEP_OPS:
            raise ValueError(f"invalid step_op: {self.step_op!r}")
        if self.plasticity_op not in PLASTICITY_OPS:
            raise ValueError(f"invalid plasticity_op: {self.plasticity_op!r}")
        if not (0.0 < math.isfinite(self.eta_base) and self.eta_base <= ETA_MAX):
            raise ValueError(f"eta_base must be finite in (0, {ETA_MAX}]")
        if not (0.0 < math.isfinite(self.eta_floor) and self.eta_floor <= self.eta_base):
            raise ValueError("eta_floor must be finite in (0, eta_base]")

    @property
    def complexity(self) -> int:
        """MDL structural complexity count (0 for baseline L_0, +1 per non-baseline primitive)."""
        baseline = ("raw_reinforce", "identity", "robbins_monro", "none")
        current = (self.signal_op, self.preconditioner_op, self.step_op, self.plasticity_op)
        return sum(1 for a, b in zip(current, baseline) if a != b)

    def spec_id(self) -> str:
        return f"{self.signal_op}|{self.preconditioner_op}|{self.step_op}|{self.plasticity_op}"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


BASELINE_OPERATOR = BregmanOperatorSpec(
    signal_op="raw_reinforce",
    preconditioner_op="identity",
    step_op="robbins_monro",
    plasticity_op="none",
)


@dataclass(frozen=True, slots=True)
class ArchitectureSpec:
    """Complete MFRI architecture ``A = (theta_0, L, M_explore_temp)``."""

    init_weights: tuple[float, ...]
    operator: BregmanOperatorSpec
    explore_temperature: float = 1.0

    def __post_init__(self) -> None:
        self.operator.validate()
        d = len(self.init_weights)
        if d < 2:
            raise ValueError("init_weights must have dimension >= 2")
        if any((not math.isfinite(w)) or w < EPS_MIN_SIMPLEX - 1e-12 for w in self.init_weights):
            raise ValueError("init_weights must be finite and >= EPS_MIN_SIMPLEX")
        if abs(sum(self.init_weights) - 1.0) > 1e-6:
            raise ValueError("init_weights must sum to 1")
        if not (0.05 <= self.explore_temperature <= 10.0):
            raise ValueError("explore_temperature out of bounds")

    def digest(self) -> str:
        return _canonical_sha256({
            "explore_temperature": round(self.explore_temperature, 6),
            "init_weights": [round(w, 8) for w in self.init_weights],
            "operator": self.operator.as_dict(),
        })


class TotalSimplexLearner:
    """Total, domain-preserving Bregman mirror learner executing ``BregmanOperatorSpec``."""

    def __init__(
        self,
        spec: BregmanOperatorSpec,
        init_weights: Sequence[float],
        *,
        eps_min: float = EPS_MIN_SIMPLEX,
    ) -> None:
        spec.validate()
        self.spec = spec
        self.eps_min = eps_min
        self.d = len(init_weights)
        dual0 = _project_zero_sum([math.log(max(eps_min, float(w))) for w in init_weights])
        self._anchor_dual = list(dual0)
        self._dual = list(dual0)
        self._theta = _floored_softmax(self._dual, eps_min=self.eps_min)

        self._step = 0
        self._reward_ema = 0.5
        self._surprise_ema = 0.15
        self._momentum = [0.0] * self.d
        self._prev_grad = [0.0] * self.d
        self._sq_grad_ema = [0.10] * self.d

    @property
    def weights(self) -> tuple[float, ...]:
        return tuple(self._theta)

    @property
    def dual_coordinates(self) -> tuple[float, ...]:
        return tuple(self._dual)

    def step(self, reward: float, contributions: Sequence[float]) -> tuple[float, ...]:
        """Execute one bounded, total mirror update and return ``theta^{(k+1)}``."""
        r = _clip(float(reward), 0.0, 1.0)
        if len(contributions) != self.d:
            raise ValueError("contributions length mismatch")
        raw_c = [max(0.0, float(c) if math.isfinite(c) else 0.0) for c in contributions]
        c_sum = sum(raw_c)
        c = [v / c_sum for v in raw_c] if c_sum > 1e-12 else [1.0 / self.d] * self.d

        self._step += 1
        k = self._step
        adv = r - self._reward_ema
        abs_adv = abs(adv)
        self._reward_ema = 0.12 * r + 0.88 * self._reward_ema
        self._surprise_ema = 0.10 * abs_adv + 0.90 * self._surprise_ema

        # 1. Update signal u_k (clamped to ||u_k||_2 <= U_MAX_NORM)
        inst_score = [adv * (c[i] - self._theta[i]) for i in range(self.d)]
        if self.spec.signal_op == "raw_reinforce":
            # Legacy uncentered update projected to dual tangent space:
            u = [adv * c[i] for i in range(self.d)]
        elif self.spec.signal_op == "natural_score":
            u = inst_score
        elif self.spec.signal_op == "momentum_score":
            self._momentum = [0.65 * self._momentum[i] + 0.35 * inst_score[i] for i in range(self.d)]
            u = list(self._momentum)
        else:  # optimistic_score
            u = [2.0 * inst_score[i] - self._prev_grad[i] for i in range(self.d)]
        self._prev_grad = inst_score

        norm_u = math.sqrt(sum(v * v for v in u))
        if norm_u > U_MAX_NORM:
            scale_u = U_MAX_NORM / norm_u
            u = [v * scale_u for v in u]

        # 2. Spectral-clamped diagonal preconditioner D_k in [D_MIN_EIG, D_MAX_EIG]
        for i in range(self.d):
            self._sq_grad_ema[i] = 0.90 * self._sq_grad_ema[i] + 0.10 * (inst_score[i] ** 2)
        if self.spec.preconditioner_op == "identity":
            diag_d = [1.0] * self.d
        elif self.spec.preconditioner_op == "adagrad_rms":
            diag_d = [_clip(math.sqrt(self._sq_grad_ema[i] + 0.04), D_MIN_EIG, D_MAX_EIG) for i in range(self.d)]
        else:  # fisher_clamped: Fisher metric on simplex has diag ~ theta_i
            diag_d = [_clip(self._theta[i] * self.d, D_MIN_EIG, D_MAX_EIG) for i in range(self.d)]

        # 3. Bounded step schedule eta_k in [0, ETA_MAX]
        rm_eta = self.spec.eta_base / math.sqrt(k + 1.0)
        if self.spec.step_op == "robbins_monro":
            eta = _clip(rm_eta, 0.0, ETA_MAX)
        elif self.spec.step_op == "constant_floor":
            eta = _clip(max(self.spec.eta_floor, rm_eta), 0.0, ETA_MAX)
        else:  # surprise_adaptive
            shock = _clip(abs_adv / max(self._surprise_ema, 0.05), 0.0, 2.0) / 2.0
            eta = _clip(self.spec.eta_floor + (self.spec.eta_base - self.spec.eta_floor) * shock, 0.0, ETA_MAX)

        # 4. Bounded plasticity / homeostatic retention gate gamma_k in [0, 1 - GAMMA_MIN_SLACK]
        max_gamma = 1.0 - GAMMA_MIN_SLACK
        if self.spec.plasticity_op == "none":
            gamma = 0.0
        elif self.spec.plasticity_op == "fixed_decay":
            gamma = _clip(0.03, 0.0, max_gamma)
        else:  # surprise_homeostasis
            gini = _gini_simplex(self._theta)
            collapse_pull = 0.15 * max(0.0, gini - 0.55)
            shift_pull = 0.12 if abs_adv > max(0.22, 1.8 * self._surprise_ema) else 0.0
            gamma = _clip(collapse_pull + shift_pull, 0.0, max_gamma)

        # Dual mirror update + zero-sum gauge projection + floored softmax
        log_theta = [math.log(max(self.eps_min, w)) for w in self._theta]
        raw_dual = [
            (1.0 - gamma) * log_theta[i]
            + gamma * self._anchor_dual[i]
            + eta * (u[i] / diag_d[i])
            for i in range(self.d)
        ]
        max_bound = math.log(1.0 / self.eps_min) + (ETA_MAX * U_MAX_NORM) / D_MIN_EIG
        clamped_dual = [_clip(v, -max_bound, max_bound) for v in raw_dual]
        self._dual = _project_zero_sum(clamped_dual)
        self._theta = _floored_softmax(self._dual, eps_min=self.eps_min)
        return tuple(self._theta)


@dataclass(frozen=True, slots=True)
class StaticVerificationReport:
    passed: bool
    max_step_l1_observed: float
    theoretical_l1_bound: float
    min_weight_observed: float
    deterministic: bool
    reason: str = "ok"


def verify_operator_totality(
    arch: ArchitectureSpec,
    *,
    stress_steps: int = 80,
) -> StaticVerificationReport:
    """Deterministic Theorem-B static & stress checker inside ``V_0``."""
    try:
        arch.operator.validate()
    except ValueError as exc:
        return StaticVerificationReport(False, 0.0, 0.0, 0.0, False, str(exc))

    d = len(arch.init_weights)
    # Theorem B step bound when gamma = 0 (with general gamma <= 0.5, bounded by 2.0 on simplex):
    theo_gamma0_l1 = 2.0 * d * EPS_MIN_SIMPLEX + (math.sqrt(d) * ETA_MAX * U_MAX_NORM) / (2.0 * D_MIN_EIG)

    adversarial_inputs: list[tuple[float, list[float]]] = [
        (0.0, [1.0] + [0.0] * (d - 1)),
        (1.0, [0.0] * (d - 1) + [1.0]),
        (0.5, [0.0] * d),
        (1.0, [1e6] + [0.0] * (d - 1)),
    ]
    rng = random.Random(104729)
    for _ in range(stress_steps):
        adversarial_inputs.append((rng.random(), [rng.random() for _ in range(d)]))

    l1 = TotalSimplexLearner(arch.operator, arch.init_weights)
    l2 = TotalSimplexLearner(arch.operator, arch.init_weights)
    max_l1 = 0.0
    min_w = min(l1.weights)

    for r, contrib in adversarial_inputs:
        prev = l1.weights
        w1 = l1.step(r, contrib)
        w2 = l2.step(r, contrib)
        if w1 != w2:
            return StaticVerificationReport(False, max_l1, theo_gamma0_l1, min_w, False, "non-deterministic")
        if any((not math.isfinite(x)) for x in w1):
            return StaticVerificationReport(False, max_l1, theo_gamma0_l1, min_w, True, "non-finite weight")
        if abs(sum(w1) - 1.0) > 1e-9:
            return StaticVerificationReport(False, max_l1, theo_gamma0_l1, min_w, True, "simplex sum violated")
        min_w = min(min_w, min(w1))
        if min_w < EPS_MIN_SIMPLEX - 1e-9:
            return StaticVerificationReport(False, max_l1, theo_gamma0_l1, min_w, True, "floor violated")
        if abs(sum(l1.dual_coordinates)) > 1e-9:
            return StaticVerificationReport(False, max_l1, theo_gamma0_l1, min_w, True, "dual gauge violated")
        step_l1 = sum(abs(a - b) for a, b in zip(w1, prev))
        max_l1 = max(max_l1, step_l1)
        if arch.operator.plasticity_op == "none" and step_l1 > theo_gamma0_l1 + 1e-9:
            return StaticVerificationReport(False, max_l1, theo_gamma0_l1, min_w, True, "exceeded Theorem-B Lipschitz bound")

    return StaticVerificationReport(True, max_l1, theo_gamma0_l1, min_w, True, "ok")


# ── Theorem A: Task Regimes & Held-Out Learning-Capacity Vector ────────


@dataclass(frozen=True, slots=True)
class TaskEpisode:
    """One task ``tau`` with strictly disjoint adaptation steps and held-out eval targets."""

    regime_name: str
    adapt_targets: tuple[tuple[float, ...], ...]       # K target simplex vectors for adaptation stream
    adapt_noise: tuple[tuple[float, ...], ...]         # observation perturbations
    eval_initial_target: tuple[float, ...]             # held-out target at step 0/K_1
    eval_final_target: tuple[float, ...]               # held-out target at step K
    transfer_target: tuple[float, ...]                 # paired downstream transfer target
    step_costs: tuple[float, ...]                      # normalized step costs c_k > 0


@dataclass(frozen=True, slots=True)
class EpisodeEvaluation:
    prior_score: float
    g_early: float
    g_total: float
    g_late: float
    g_transfer: float
    composite_utility: float
    capabilities: tuple[float, ...]  # (adapt, transfer, retention, stability, efficiency)


def _alignment_reward(weights: Sequence[float], target: Sequence[float]) -> float:
    """Bounded reward in ``[0, 1]`` measuring alignment ``1 - 0.5 * ||w - target||_1``."""
    l1 = sum(abs(a - b) for a, b in zip(weights, target))
    return _clip(1.0 - 0.5 * l1, 0.0, 1.0)


def _psi_rate(delta_r: float, cost_sum: float, g_max: float = 0.45) -> float:
    rate = delta_r / max(cost_sum, 1e-9)
    return _clip(0.5 * (1.0 + rate / g_max), 0.0, 1.0)


def evaluate_architecture_episode(
    arch: ArchitectureSpec,
    episode: TaskEpisode,
    *,
    lambda_prior: float = 0.10,
    g_weights: tuple[float, float, float, float] = (0.25, 0.35, 0.15, 0.25),
) -> EpisodeEvaluation:
    """Evaluate ``arch`` on ``episode`` using Williams score-function rollouts and held-out targets."""
    learner = TotalSimplexLearner(arch.operator, arch.init_weights)
    k_total = len(episode.adapt_targets)
    k_early = max(1, k_total // 3)
    d = len(arch.init_weights)

    # Disjoint held-out evaluation BEFORE adaptation:
    r0_early = _alignment_reward(learner.weights, episode.eval_initial_target)
    r0_final = _alignment_reward(learner.weights, episode.eval_final_target)
    r_early_eval = r0_early
    oscillation_sum = 0.0
    pert_scale = 0.18 * _clip(arch.explore_temperature, 0.2, 2.5)

    for idx in range(k_total):
        target = episode.adapt_targets[idx]
        noise = episode.adapt_noise[idx]
        w_cur = learner.weights
        # Exploratory action c_k sampled around current policy w_cur; training
        # reward evaluates c_k against target_k so E[(r_k - b)(c_k - w_cur)]
        # aligns with the true policy gradient even immediately after regime shifts:
        raw_action = [max(0.01, w_cur[j] + pert_scale * noise[j]) for j in range(d)]
        act_sum = sum(raw_action)
        c_action = [v / act_sum for v in raw_action]
        train_r = _alignment_reward(c_action, target)

        w_next = learner.step(train_r, c_action)
        oscillation_sum += sum(abs(a - b) for a, b in zip(w_next, w_cur))
        if idx + 1 == k_early:
            r_early_eval = _alignment_reward(w_next, episode.eval_initial_target)

    w_final = learner.weights
    rk_final = _alignment_reward(w_final, episode.eval_final_target)
    rk_initial_retention = _alignment_reward(w_final, episode.eval_initial_target)
    g_transfer = _alignment_reward(w_final, episode.transfer_target)

    # Normalize step costs so unit-cost episode has total nominal budget 1.0:
    norm_factor = float(max(1, k_total))
    cost_early = sum(episode.step_costs[:k_early]) / (norm_factor * (k_early / norm_factor))
    cost_total = sum(episode.step_costs) / norm_factor
    cost_late = sum(episode.step_costs[k_early:]) / max(1.0, float(k_total - k_early))

    g_early = _psi_rate(r_early_eval - r0_early, cost_early)
    g_total = _psi_rate(rk_final - r0_final, cost_total)
    g_late = _psi_rate(rk_final - _alignment_reward(arch.init_weights, episode.eval_final_target), cost_late)

    g_vec = (g_early, g_total, g_late, g_transfer)
    g_dot = sum(w * g for w, g in zip(g_weights, g_vec))
    utility = _clip(lambda_prior * r0_final + (1.0 - lambda_prior) * g_dot, 0.0, 1.0)

    stability = _clip(1.0 - (oscillation_sum / max(1, k_total)) * 1.5, 0.0, 1.0)
    retention = _clip(0.35 * rk_initial_retention + 0.65 * rk_final, 0.0, 1.0)
    efficiency = _clip(rk_final / max(0.5, cost_total), 0.0, 1.0)
    capabilities = (g_total, g_transfer, retention, stability, efficiency)

    return EpisodeEvaluation(
        prior_score=r0_final,
        g_early=g_early,
        g_total=g_total,
        g_late=g_late,
        g_transfer=g_transfer,
        composite_utility=utility,
        capabilities=capabilities,
    )


class TaskRegimeFamily:
    """Broad multi-regime task distribution family ``Q_1, ..., Q_R`` supporting CRN coupling."""

    REGIMES: tuple[str, ...] = (
        "stationary_specialist",
        "abrupt_regime_switch",
        "multi_switch_nonstationary",
        "noisy_drifting_shift",
    )

    def __init__(self, *, dims: int = 4, horizon: int = 36) -> None:
        self.dims = dims
        self.horizon = horizon
        self._archetypes: tuple[tuple[float, ...], ...] = (
            (0.64, 0.14, 0.12, 0.10),  # debugging-like (recency dominant)
            (0.10, 0.16, 0.38, 0.36),  # architecture-like (semantic + entropy)
            (0.12, 0.58, 0.18, 0.12),  # data/pipeline-like (frequency dominant)
            (0.14, 0.12, 0.20, 0.54),  # security/audit-like (entropy dominant)
        )

    def sample_anchor(self, rng: random.Random) -> TaskEpisode:
        """Sample from fixed anchor distribution ``P_anchor``."""
        idx = rng.randrange(len(self._archetypes))
        t1 = self._archetypes[idx]
        t2 = self._archetypes[(idx + 1) % len(self._archetypes)]
        mid = self.horizon // 2
        targets = tuple(t1 if k < mid else t2 for k in range(self.horizon))
        noise = tuple(tuple(rng.gauss(0.0, 1.0) for _ in range(self.dims)) for _ in range(self.horizon))
        costs = tuple(1.0 for _ in range(self.horizon))
        return TaskEpisode(
            regime_name="anchor",
            adapt_targets=targets,
            adapt_noise=noise,
            eval_initial_target=t1,
            eval_final_target=t2,
            transfer_target=t2,
            step_costs=costs,
        )

    def sample_regime(self, regime: str, seed_int: int) -> TaskEpisode:
        """Deterministically sample from ``Q_r`` coupled by common seed ``seed_int``."""
        rng = random.Random((seed_int * 2654435761 + hash(regime)) & 0xFFFFFFFFFFFFFFFF)
        a0 = self._archetypes[rng.randrange(len(self._archetypes))]
        a1 = self._archetypes[rng.randrange(len(self._archetypes))]
        if a1 == a0:
            a1 = self._archetypes[(self._archetypes.index(a0) + 1) % len(self._archetypes)]
        a2 = self._archetypes[(self._archetypes.index(a1) + 1) % len(self._archetypes)]

        targets: list[tuple[float, ...]] = []
        noise_scale = 1.0
        if regime == "stationary_specialist":
            targets = [a0 for _ in range(self.horizon)]
            eval_init, eval_fin, trans = a0, a0, a0
        elif regime == "abrupt_regime_switch":
            # Warmup long enough for Robbins-Monro to freeze, then abrupt switch:
            pivot = (self.horizon * 3) // 5
            targets = [a0 if k < pivot else a1 for k in range(self.horizon)]
            eval_init, eval_fin, trans = a0, a1, a1
        elif regime == "multi_switch_nonstationary":
            s1 = self.horizon // 3
            s2 = (2 * self.horizon) // 3
            for k in range(self.horizon):
                targets.append(a0 if k < s1 else (a1 if k < s2 else a2))
            eval_init, eval_fin, trans = a0, a2, a2
        elif regime == "noisy_drifting_shift":
            noise_scale = 1.4
            for k in range(self.horizon):
                alpha = k / max(1, self.horizon - 1)
                interp = tuple((1.0 - alpha) * a0[j] + alpha * a1[j] for j in range(self.dims))
                targets.append(interp)
            eval_init, eval_fin, trans = a0, a1, a1
        else:
            raise ValueError(f"unknown regime: {regime!r}")

        noise = tuple(
            tuple(rng.gauss(0.0, noise_scale) for _ in range(self.dims))
            for _ in range(self.horizon)
        )
        costs = tuple(1.0 for _ in range(self.horizon))
        return TaskEpisode(
            regime_name=regime,
            adapt_targets=tuple(targets),
            adapt_noise=noise,
            eval_initial_target=eval_init,
            eval_final_target=eval_fin,
            transfer_target=trans,
            step_costs=costs,
        )


# ── Theorem E: Resolution Horizon & Stagnation Taxonomy ────────────────


def resolution_horizon(delta_transfer_t: float, max_confirm_samples: int) -> float:
    """Minimum detectable minimax improvement ``Theta(sqrt(ln(1/delta_t) / N_max))`` (Theorem E)."""
    if delta_transfer_t <= 0.0 or max_confirm_samples < 1:
        return 1.0
    return math.sqrt((2.0 * math.log(1.0 / delta_transfer_t)) / float(max_confirm_samples))


def classify_stagnation(
    *,
    observed_explore_gain: float,
    min_barrier_margin: float,
    delta_transfer_t: float,
    max_confirm_samples: int,
) -> str:
    """Classify non-promotion cause per Theorem E's five-regime taxonomy."""
    res_wall = resolution_horizon(delta_transfer_t, max_confirm_samples)
    if min_barrier_margin <= 0.015:
        return "barrier_saturation"
    if 0.0 < observed_explore_gain < res_wall:
        return "sample_complexity_wall"
    if observed_explore_gain <= 0.0:
        return "dsl_expressivity_or_local_trap"
    return "confirmation_variance_unconfirmed"


# ── Stage 2: Immutable Verification Kernel V_0 (Theorems B, C, D, 1*) ──


@dataclass(frozen=True, slots=True)
class GenerationCertificate:
    """Immutable audit certificate emitted by ``ImmutableVerifierV0`` at generation ``t``."""

    generation: int
    mode: PromotionMode
    promoted: bool
    incumbent_digest: str
    candidate_digest: str
    candidate_operator: str
    witness_regime: str
    delta_total: float
    delta_transfer: float
    delta_per_barrier: float
    samples_used: int
    static_passed: bool
    transfer_certified: bool
    barriers_certified: bool
    regime_e_max: dict[str, float]
    barrier_e_max: list[float]
    confirm_minimax_gain: float
    resolution_wall: float
    diagnosis: str
    prev_cert_digest: str
    cert_digest: str = ""

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


class ImmutableVerifierV0:
    """Trusted Verification Boundary ``V_0`` enforcing Theorems B, C, D, and 1*.

    Holds its own private confirmation RNG, capability floors ``c_min``, barrier
    contraction rates ``kappa``, summable ``delta_t`` schedule, and hash-chained
    promotion/rollback log. Stage-1 exploration has no write access to ``V_0``.
    """

    def __init__(
        self,
        task_family: TaskRegimeFamily,
        *,
        capability_floors: tuple[float, ...] = (0.42, 0.45, 0.45, 0.45, 0.40),
        barrier_kappas: tuple[float, ...] = (0.25, 0.25, 0.25, 0.25, 0.25),
        total_delta: float = 0.05,
        transfer_budget_share: float = 0.50,
        max_confirm_samples: int = 160,
        confirm_seed: int = 99182736,
    ) -> None:
        if not 0.0 < total_delta < 1.0:
            raise ValueError("total_delta must be in (0, 1)")
        if not 0.0 < transfer_budget_share < 1.0:
            raise ValueError("transfer_budget_share must be in (0, 1)")
        if len(capability_floors) != len(barrier_kappas):
            raise ValueError("capability_floors and barrier_kappas length mismatch")
        self._family = task_family
        self._floors = capability_floors
        self._kappas = barrier_kappas
        self._total_delta = total_delta
        self._transfer_share = transfer_budget_share
        self._max_samples = max(10, int(max_confirm_samples))
        self._confirm_rng = random.Random(confirm_seed)

        self._generation = 0
        self._history: list[ArchitectureSpec] = []
        self._certificates: list[GenerationCertificate] = []
        self._head_digest = "sha256:" + ("0" * 64)

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def certificates(self) -> tuple[GenerationCertificate, ...]:
        return tuple(self._certificates)

    def initialize(self, initial_arch: ArchitectureSpec) -> StaticVerificationReport:
        if self._history:
            raise RuntimeError("ImmutableVerifierV0 already initialized")
        rep = verify_operator_totality(initial_arch)
        if not rep.passed:
            raise ValueError(f"initial architecture failed Theorem B: {rep.reason}")
        self._history.append(initial_arch)
        return rep

    @property
    def incumbent(self) -> ArchitectureSpec:
        if not self._history:
            raise RuntimeError("ImmutableVerifierV0 not initialized")
        return self._history[-1]

    def rollback(self) -> ArchitectureSpec:
        """Roll back to the previous certified architecture."""
        if len(self._history) > 1:
            self._history.pop()
        return self._history[-1]

    def certify_and_maybe_promote(
        self,
        candidate: ArchitectureSpec,
        *,
        witness_regime: str,
        mode: PromotionMode = "operator",
        observed_explore_gain: float = 0.0,
        custom_evaluator: Callable[[ArchitectureSpec, TaskEpisode], EpisodeEvaluation] | None = None,
    ) -> GenerationCertificate:
        """Execute Stage-2 independent confirmation (Unified Theorem 1*)."""
        incumbent = self.incumbent
        if mode == "operator":
            # Mode 1: enforce frozen init_weights and explore_temperature!
            candidate = ArchitectureSpec(
                init_weights=incumbent.init_weights,
                operator=candidate.operator,
                explore_temperature=incumbent.explore_temperature,
            )

        self._generation += 1
        t = self._generation
        # Summable Basel schedule: sum_{t=1}^inf 6 / (pi^2 * t^2) = 1
        delta_total = (6.0 * self._total_delta) / ((math.pi ** 2) * (t ** 2))
        delta_transfer = self._transfer_share * delta_total
        m_dims = len(self._floors)
        delta_per_barrier = ((1.0 - self._transfer_share) * delta_total) / m_dims

        eval_fn = custom_evaluator or evaluate_architecture_episode
        regimes = self._family.REGIMES
        if witness_regime not in regimes:
            witness_regime = regimes[0]

        static_rep = verify_operator_totality(candidate)
        if not static_rep.passed:
            return self._seal_certificate(
                t=t,
                mode=mode,
                promoted=False,
                incumbent=incumbent,
                candidate=candidate,
                witness_regime=witness_regime,
                delta_total=delta_total,
                delta_transfer=delta_transfer,
                delta_per_barrier=delta_per_barrier,
                samples_used=0,
                static_passed=False,
                transfer_certified=False,
                barriers_certified=False,
                regime_e_max={r: 1.0 for r in regimes},
                barrier_e_max=[1.0] * m_dims,
                confirm_minimax_gain=0.0,
                diagnosis=f"static_rejected:{static_rep.reason}",
            )

        # Theorem D: R parallel ONS BettingEProcess instances (no 1/R Bonferroni penalty!)
        transfer_procs = {
            r: BettingEProcess(null_risk=0.50, delta=delta_transfer)
            for r in regimes
        }

        # Theorem C: m parallel ONS BettingEProcess instances on exact rescaled paired margins
        barrier_procs: list[BettingEProcess] = []
        barrier_bounds: list[tuple[float, float]] = []
        for j in range(m_dims):
            c_min = self._floors[j]
            kap = self._kappas[j]
            lo_j = -c_min - (1.0 - kap) * (1.0 - c_min)
            span_j = 2.0 - kap
            alpha_bar_j = (-lo_j) / span_j
            barrier_bounds.append((lo_j, span_j))
            barrier_procs.append(BettingEProcess(null_risk=alpha_bar_j, delta=delta_per_barrier))

        regime_u_sums = {r: 0.0 for r in regimes}
        inc_witness_sum = 0.0
        min_bar_margin = 1.0
        samples = 0

        for step_idx in range(1, self._max_samples + 1):
            samples = step_idx
            seed_i = self._confirm_rng.getrandbits(62)

            # 1. Anchor sample for Theorem-C paired barrier margins:
            anc_ep = self._family.sample_anchor(self._confirm_rng)
            ev_cand_anc = eval_fn(candidate, anc_ep)
            ev_inc_anc = eval_fn(incumbent, anc_ep)
            for j in range(m_dims):
                c_min = self._floors[j]
                kap = self._kappas[j]
                h_new = ev_cand_anc.capabilities[j] - c_min
                h_old = ev_inc_anc.capabilities[j] - c_min
                min_bar_margin = min(min_bar_margin, h_new)
                b_val = h_new - (1.0 - kap) * h_old
                lo_j, span_j = barrier_bounds[j]
                y_val = _clip((b_val - lo_j) / span_j, 0.0, 1.0)
                barrier_procs[j].update(y_val)

            # 2. Shift samples across R regimes coupled by seed_i (Theorem D):
            witness_ep = self._family.sample_regime(witness_regime, seed_i)
            u_inc_witness = eval_fn(incumbent, witness_ep).composite_utility
            inc_witness_sum += u_inc_witness

            for r in regimes:
                ep_r = witness_ep if r == witness_regime else self._family.sample_regime(r, seed_i)
                u_cand_r = eval_fn(candidate, ep_r).composite_utility
                regime_u_sums[r] += u_cand_r
                d_val = _clip(0.5 * (1.0 + u_cand_r - u_inc_witness), 0.0, 1.0)
                transfer_procs[r].update(d_val)

            # Optional stopping check: stop immediately once all conditions certify!
            if all(p.rejected for p in transfer_procs.values()) and all(bp.rejected for bp in barrier_procs):
                break

        transfer_ok = all(p.rejected for p in transfer_procs.values())
        barriers_ok = all(bp.rejected for bp in barrier_procs)
        promoted = transfer_ok and barriers_ok

        min_cand_regime = min(regime_u_sums[r] / max(1, samples) for r in regimes)
        inc_witness_mean = inc_witness_sum / max(1, samples)
        confirm_gain = min_cand_regime - inc_witness_mean

        if promoted:
            self._history.append(candidate)
            diagnosis = "promoted_certified"
        else:
            diagnosis = classify_stagnation(
                observed_explore_gain=observed_explore_gain,
                min_barrier_margin=min_bar_margin,
                delta_transfer_t=delta_transfer,
                max_confirm_samples=self._max_samples,
            )

        return self._seal_certificate(
            t=t,
            mode=mode,
            promoted=promoted,
            incumbent=incumbent,
            candidate=candidate,
            witness_regime=witness_regime,
            delta_total=delta_total,
            delta_transfer=delta_transfer,
            delta_per_barrier=delta_per_barrier,
            samples_used=samples,
            static_passed=True,
            transfer_certified=transfer_ok,
            barriers_certified=barriers_ok,
            regime_e_max={r: round(p.max_wealth, 6) for r, p in transfer_procs.items()},
            barrier_e_max=[round(bp.max_wealth, 6) for bp in barrier_procs],
            confirm_minimax_gain=round(confirm_gain, 6),
            diagnosis=diagnosis,
        )

    def _seal_certificate(
        self,
        *,
        t: int,
        mode: PromotionMode,
        promoted: bool,
        incumbent: ArchitectureSpec,
        candidate: ArchitectureSpec,
        witness_regime: str,
        delta_total: float,
        delta_transfer: float,
        delta_per_barrier: float,
        samples_used: int,
        static_passed: bool,
        transfer_certified: bool,
        barriers_certified: bool,
        regime_e_max: dict[str, float],
        barrier_e_max: list[float],
        confirm_minimax_gain: float,
        diagnosis: str,
    ) -> GenerationCertificate:
        res_wall = round(resolution_horizon(delta_transfer, self._max_samples), 6)
        body = {
            "barrier_e_max": barrier_e_max,
            "barriers_certified": barriers_certified,
            "candidate_digest": candidate.digest(),
            "candidate_operator": candidate.operator.spec_id(),
            "confirm_minimax_gain": confirm_minimax_gain,
            "delta_per_barrier": delta_per_barrier,
            "delta_total": delta_total,
            "delta_transfer": delta_transfer,
            "diagnosis": diagnosis,
            "generation": t,
            "incumbent_digest": incumbent.digest(),
            "mode": mode,
            "prev_cert_digest": self._head_digest,
            "promoted": promoted,
            "regime_e_max": regime_e_max,
            "resolution_wall": res_wall,
            "samples_used": samples_used,
            "static_passed": static_passed,
            "transfer_certified": transfer_certified,
            "witness_regime": witness_regime,
        }
        digest = _canonical_sha256(body)
        self._head_digest = digest
        cert = GenerationCertificate(cert_digest=digest, **body)
        self._certificates.append(cert)
        return cert


# ── Stage 1: Failure Bottleneck, IDS Exploration & 2^k Ablation ────────


@dataclass(slots=True)
class _CandidatePosterior:
    spec: BregmanOperatorSpec
    n: int = 0
    mean: float = 0.50
    m2: float = 0.04  # prior variance scale

    @property
    def variance(self) -> float:
        return max(1e-4, self.m2 / max(1, self.n + 2))

    def update(self, val: float) -> None:
        self.n += 1
        delta = val - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (val - self.mean)


@dataclass(frozen=True, slots=True)
class Stage1DiscoveryReport:
    failure_signature: str
    witness_regime: str
    selected_operator: BregmanOperatorSpec
    explore_minimax_gain: float
    shapley_attributions: dict[str, float]
    coalition_count_evaluated: int


class VerifiedMetaOptimizer:
    """Two-stage MFRI meta-optimizer pairing IDS/ablation Stage 1 with ``ImmutableVerifierV0``."""

    def __init__(
        self,
        verifier: ImmutableVerifierV0,
        task_family: TaskRegimeFamily,
        *,
        explore_seed: int = 20261126,
    ) -> None:
        self.verifier = verifier
        self.task_family = task_family
        self._explore_rng = random.Random(explore_seed)

    def diagnose_incumbent(
        self, incumbent: ArchitectureSpec, *, episodes_per_regime: int = 8
    ) -> tuple[str, str, dict[str, float]]:
        """Extract dual-target failure bottleneck signature ``Z_t`` and worst regime ``hat{s}_t``."""
        regime_means: dict[str, float] = {}
        late_gains: list[float] = []
        stabilities: list[float] = []

        for r in self.task_family.REGIMES:
            vals: list[float] = []
            for _ in range(episodes_per_regime):
                seed = self._explore_rng.getrandbits(60)
                ep = self.task_family.sample_regime(r, seed)
                ev = evaluate_architecture_episode(incumbent, ep)
                vals.append(ev.composite_utility)
                if r in ("abrupt_regime_switch", "multi_switch_nonstationary"):
                    late_gains.append(ev.g_total)
                stabilities.append(ev.capabilities[3])
            regime_means[r] = sum(vals) / len(vals)

        witness_regime = min(self.task_family.REGIMES, key=lambda r: regime_means[r])
        mean_shift_gain = sum(late_gains) / max(1, len(late_gains))
        mean_stab = sum(stabilities) / max(1, len(stabilities))

        if mean_shift_gain < 0.56:
            sig = "nonstationary_plasticity_freeze"
        elif mean_stab < 0.65:
            sig = "high_variance_step_oscillation"
        else:
            sig = "uncentered_credit_assignment"
        return sig, witness_regime, regime_means

    def synthesize_candidates(
        self, incumbent_op: BregmanOperatorSpec, failure_signature: str, *, pool_size: int = 12
    ) -> list[BregmanOperatorSpec]:
        """Synthesize distinct operators in ``L_total`` conditioned on ``Z_t``."""
        candidates: dict[str, BregmanOperatorSpec] = {}

        # Bottleneck-conditioned proposals + cross-slot compositions:
        prioritized_steps: tuple[StepOp, ...] = (
            ("surprise_adaptive", "constant_floor", "robbins_monro")
            if failure_signature == "nonstationary_plasticity_freeze"
            else STEP_OPS
        )
        prioritized_signals: tuple[SignalOp, ...] = (
            ("natural_score", "momentum_score", "optimistic_score", "raw_reinforce")
            if failure_signature in ("nonstationary_plasticity_freeze", "uncentered_credit_assignment")
            else SIGNAL_OPS
        )

        for sig_op in prioritized_signals:
            for step_op in prioritized_steps:
                for plast_op in ("surprise_homeostasis", "fixed_decay", "none"):
                    for prec_op in ("adagrad_rms", "identity", "fisher_clamped"):
                        cand = BregmanOperatorSpec(
                            signal_op=sig_op,
                            preconditioner_op=prec_op,
                            step_op=step_op,
                            plasticity_op=plast_op,
                        )
                        if cand.spec_id() != incumbent_op.spec_id():
                            candidates[cand.spec_id()] = cand
                        if len(candidates) >= pool_size * 3:
                            break
                    if len(candidates) >= pool_size * 3:
                        break
                if len(candidates) >= pool_size * 3:
                    break
            if len(candidates) >= pool_size * 3:
                break

        pool = list(candidates.values())
        self._explore_rng.shuffle(pool)
        # Keep top bottleneck-targeted structured candidates + diverse random draws:
        targeted = [
            BregmanOperatorSpec("natural_score", "adagrad_rms", "surprise_adaptive", "surprise_homeostasis"),
            BregmanOperatorSpec("momentum_score", "adagrad_rms", "constant_floor", "surprise_homeostasis"),
            BregmanOperatorSpec("optimistic_score", "fisher_clamped", "surprise_adaptive", "fixed_decay"),
            BregmanOperatorSpec("natural_score", "identity", "constant_floor", "none"),
        ]
        ordered: list[BregmanOperatorSpec] = []
        seen = {incumbent_op.spec_id()}
        for op in targeted + pool:
            if op.spec_id() not in seen:
                seen.add(op.spec_id())
                ordered.append(op)
            if len(ordered) >= pool_size:
                break
        return ordered

    def _evaluate_minimax_explore(
        self, arch: ArchitectureSpec, seeds: Sequence[int]
    ) -> float:
        per_regime = []
        for r in self.task_family.REGIMES:
            vals = [
                evaluate_architecture_episode(arch, self.task_family.sample_regime(r, s)).composite_utility
                for s in seeds
            ]
            per_regime.append(sum(vals) / len(vals))
        return min(per_regime)

    def select_candidate_stage1(
        self,
        incumbent: ArchitectureSpec,
        *,
        ids_budget: int = 36,
        pool_size: int = 10,
    ) -> Stage1DiscoveryReport:
        """Run Stage-1 diagnosis, cost-sensitive IDS screening, and ``2^k`` coalition ablation."""
        sig, witness_regime, inc_regime_means = self.diagnose_incumbent(incumbent)
        inc_minimax = min(inc_regime_means.values())
        pool = self.synthesize_candidates(incumbent.operator, sig, pool_size=pool_size)

        posteriors = [_CandidatePosterior(spec=op) for op in pool]
        obs_noise_var = 0.01

        # Warm-start 1 rollout each, then allocate via Information Ratio Psi = Delta^2 / I:
        for step in range(ids_budget):
            seed = self._explore_rng.getrandbits(60)
            if step < len(posteriors):
                chosen = posteriors[step]
            else:
                best_ucb = max(p.mean + 1.65 * math.sqrt(p.variance) for p in posteriors)
                # Minimize Russo-Van Roy Information Ratio Psi_i = gap_i^2 / info_gain_i:
                chosen = min(
                    posteriors,
                    key=lambda p: (
                        max(1e-4, best_ucb - p.mean) ** 2
                    ) / max(1e-9, 0.5 * math.log(1.0 + p.variance / obs_noise_var)),
                )
            cand_arch = ArchitectureSpec(
                init_weights=incumbent.init_weights,
                operator=chosen.spec,
                explore_temperature=incumbent.explore_temperature,
            )
            # Evaluate on current minimax bottleneck & random shift regime:
            r_pick = witness_regime if step % 2 == 0 else self.task_family.REGIMES[step % len(self.task_family.REGIMES)]
            u = evaluate_architecture_episode(
                cand_arch, self.task_family.sample_regime(r_pick, seed)
            ).composite_utility
            chosen.update(u)

        top_raw = max(posteriors, key=lambda p: p.mean - 0.5 * math.sqrt(p.variance)).spec

        # Controlled 2^k coalition ablation + diagnostic Shapley values (Section 7.3 / Review #9):
        slot_names = ("signal_op", "preconditioner_op", "step_op", "plasticity_op")
        inc_vals = (
            incumbent.operator.signal_op,
            incumbent.operator.preconditioner_op,
            incumbent.operator.step_op,
            incumbent.operator.plasticity_op,
        )
        top_vals = (
            top_raw.signal_op,
            top_raw.preconditioner_op,
            top_raw.step_op,
            top_raw.plasticity_op,
        )
        diff_slots = [idx for idx in range(4) if inc_vals[idx] != top_vals[idx]]
        ablation_seeds = [self._explore_rng.getrandbits(60) for _ in range(8)]

        k = len(diff_slots)
        coalition_scores: dict[int, float] = {}
        coalition_specs: dict[int, BregmanOperatorSpec] = {}
        for mask in range(1 << k):
            vals = list(inc_vals)
            for bit_pos, slot_idx in enumerate(diff_slots):
                if (mask >> bit_pos) & 1:
                    vals[slot_idx] = top_vals[slot_idx]
            spec_m = BregmanOperatorSpec(
                signal_op=vals[0],          # type: ignore[arg-type]
                preconditioner_op=vals[1],  # type: ignore[arg-type]
                step_op=vals[2],            # type: ignore[arg-type]
                plasticity_op=vals[3],      # type: ignore[arg-type]
            )
            arch_m = ArchitectureSpec(
                init_weights=incumbent.init_weights,
                operator=spec_m,
                explore_temperature=incumbent.explore_temperature,
            )
            coalition_specs[mask] = spec_m
            coalition_scores[mask] = self._evaluate_minimax_explore(arch_m, ablation_seeds)

        # Exact Shapley values computed strictly as diagnostics:
        shapley: dict[str, float] = {}
        fact = math.factorial
        for bit_pos, slot_idx in enumerate(diff_slots):
            phi = 0.0
            for mask in range(1 << k):
                if (mask >> bit_pos) & 1:
                    continue
                s_size = bin(mask).count("1")
                weight = (fact(s_size) * fact(k - s_size - 1)) / fact(k)
                phi += weight * (coalition_scores[mask | (1 << bit_pos)] - coalition_scores[mask])
            shapley[slot_names[slot_idx]] = round(phi, 6)

        # Select non-empty coalition maximizing minimax explore score minus tiny MDL tie-breaker
        # (preserves synergistic pairs even if individual marginals are negative!):
        non_empty_masks = [m for m in range(1, 1 << k)] or [0]
        best_mask = max(
            non_empty_masks,
            key=lambda m: coalition_scores[m] - 0.001 * bin(m).count("1"),
        )
        chosen_spec = coalition_specs[best_mask]
        explore_gain = coalition_scores[best_mask] - max(inc_minimax, coalition_scores.get(0, inc_minimax))

        return Stage1DiscoveryReport(
            failure_signature=sig,
            witness_regime=witness_regime,
            selected_operator=chosen_spec,
            explore_minimax_gain=round(explore_gain, 6),
            shapley_attributions=shapley,
            coalition_count_evaluated=len(coalition_scores),
        )

    def step_generation(
        self, *, mode: PromotionMode = "operator", ids_budget: int = 36
    ) -> tuple[Stage1DiscoveryReport, GenerationCertificate]:
        """Run one complete two-stage MFRI generation (Stage 1 explore -> Stage 2 V_0 confirm)."""
        inc = self.verifier.incumbent
        stage1 = self.select_candidate_stage1(inc, ids_budget=ids_budget)
        cand_arch = ArchitectureSpec(
            init_weights=inc.init_weights,
            operator=stage1.selected_operator,
            explore_temperature=inc.explore_temperature,
        )
        cert = self.verifier.certify_and_maybe_promote(
            cand_arch,
            witness_regime=stage1.witness_regime,
            mode=mode,
            observed_explore_gain=stage1.explore_minimax_gain,
        )
        return stage1, cert


__all__ = [
    "ArchitectureSpec",
    "BASELINE_OPERATOR",
    "BregmanOperatorSpec",
    "EpisodeEvaluation",
    "GenerationCertificate",
    "ImmutableVerifierV0",
    "Stage1DiscoveryReport",
    "StaticVerificationReport",
    "TaskEpisode",
    "TaskRegimeFamily",
    "TotalSimplexLearner",
    "VerifiedMetaOptimizer",
    "classify_stagnation",
    "evaluate_architecture_episode",
    "resolution_horizon",
    "verify_operator_totality",
]
