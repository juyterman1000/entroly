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
  ``delta_{t,j}^{barrier}``. A positive margin alone only contracts the floor
  deficit: with an incumbent below ``c_j^min`` it is satisfiable by a candidate
  that is still below the floor. Each dimension therefore also runs a floor
  process on ``c_j(A'_t) > c_j^min`` directly, and a barrier is certified only
  when both reject (intersection-union, so no extra budget split).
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

SignalOp = Literal[
    "raw_reinforce", "natural_score", "momentum_score", "optimistic_score"
]
PrecondOp = Literal[
    "identity", "adagrad_rms", "fisher_clamped", "sherman_morrison_kalman"
]
StepOp = Literal["robbins_monro", "constant_floor", "surprise_adaptive"]
PlasticityOp = Literal["none", "fixed_decay", "surprise_homeostasis"]
PromotionMode = Literal["operator", "architecture"]
AmbiguityMode = Literal["polytopic", "cvar", "kl", "nominal"]

SIGNAL_OPS: tuple[SignalOp, ...] = (
    "raw_reinforce",
    "natural_score",
    "momentum_score",
    "optimistic_score",
)
PRECOND_OPS: tuple[PrecondOp, ...] = (
    "identity",
    "adagrad_rms",
    "fisher_clamped",
    "sherman_morrison_kalman",
)
STEP_OPS: tuple[StepOp, ...] = ("robbins_monro", "constant_floor", "surprise_adaptive")
PLASTICITY_OPS: tuple[PlasticityOp, ...] = (
    "none",
    "fixed_decay",
    "surprise_homeostasis",
)

# Theorem B structural domain constants
EPS_MIN_SIMPLEX = 0.02
U_MAX_NORM = 2.0
D_MIN_EIG = 0.20
D_MAX_EIG = 5.00
ETA_MAX = 1.50
GAMMA_MIN_SLACK = 0.50  # 0 <= gamma <= 1 - GAMMA_MIN_SLACK = 0.50


def _canonical_sha256(payload: object) -> str:
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def stable_hash64(obj: object) -> int:
    """Process-independent 64-bit hash of ``repr(obj)``.

    Python's built-in ``hash(str)`` is salted per process (PYTHONHASHSEED), so
    seeding RNGs with it silently breaks cross-process reproducibility of
    certificates. Every seed derivation in this module uses this helper instead.
    """
    digest = hashlib.blake2b(repr(obj).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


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


def _floored_softmax(
    dual_y: Sequence[float], eps_min: float = EPS_MIN_SIMPLEX
) -> list[float]:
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
        if not (
            0.0 < math.isfinite(self.eta_floor) and self.eta_floor <= self.eta_base
        ):
            raise ValueError("eta_floor must be finite in (0, eta_base]")

    @property
    def complexity(self) -> int:
        """MDL structural complexity count (0 for baseline L_0, +1 per non-baseline primitive)."""
        baseline = ("raw_reinforce", "identity", "robbins_monro", "none")
        current = (
            self.signal_op,
            self.preconditioner_op,
            self.step_op,
            self.plasticity_op,
        )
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
        if any(
            (not math.isfinite(w)) or w < EPS_MIN_SIMPLEX - 1e-12
            for w in self.init_weights
        ):
            raise ValueError("init_weights must be finite and >= EPS_MIN_SIMPLEX")
        if abs(sum(self.init_weights) - 1.0) > 1e-6:
            raise ValueError("init_weights must sum to 1")
        if not (0.05 <= self.explore_temperature <= 10.0):
            raise ValueError("explore_temperature out of bounds")

    def digest(self) -> str:
        return _canonical_sha256(
            {
                "explore_temperature": round(self.explore_temperature, 6),
                "init_weights": [round(w, 8) for w in self.init_weights],
                "operator": self.operator.as_dict(),
            }
        )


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
        dual0 = _project_zero_sum(
            [math.log(max(eps_min, float(w))) for w in init_weights]
        )
        self._anchor_dual = list(dual0)
        self._dual = list(dual0)
        self._theta = _floored_softmax(self._dual, eps_min=self.eps_min)

        self._step = 0
        self._reward_ema = 0.5
        self._surprise_ema = 0.15
        self._momentum = [0.0] * self.d
        self._prev_grad = [0.0] * self.d
        self._sq_grad_ema = [0.10] * self.d
        self._kalman_dir = [0.0] * self.d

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
            self._momentum = [
                0.65 * self._momentum[i] + 0.35 * inst_score[i] for i in range(self.d)
            ]
            u = list(self._momentum)
        else:  # optimistic_score
            u = [2.0 * inst_score[i] - self._prev_grad[i] for i in range(self.d)]
        self._prev_grad = inst_score

        norm_u = math.sqrt(sum(v * v for v in u))
        if norm_u > U_MAX_NORM:
            scale_u = U_MAX_NORM / norm_u
            u = [v * scale_u for v in u]

        # 2. Spectral-clamped preconditioner D_k in [D_MIN_EIG, D_MAX_EIG + NU_SM] (Theorems B & G)
        for i in range(self.d):
            self._sq_grad_ema[i] = 0.90 * self._sq_grad_ema[i] + 0.10 * (
                inst_score[i] ** 2
            )
            self._kalman_dir[i] = 0.80 * self._kalman_dir[i] + 0.20 * inst_score[i]

        if self.spec.preconditioner_op == "identity":
            precond_u = list(u)
        elif self.spec.preconditioner_op == "adagrad_rms":
            diag_d = [
                _clip(math.sqrt(self._sq_grad_ema[i] + 0.04), D_MIN_EIG, D_MAX_EIG)
                for i in range(self.d)
            ]
            precond_u = [u[i] / diag_d[i] for i in range(self.d)]
        elif self.spec.preconditioner_op == "fisher_clamped":
            diag_d = [
                _clip(self._theta[i] * self.d, D_MIN_EIG, D_MAX_EIG)
                for i in range(self.d)
            ]
            precond_u = [u[i] / diag_d[i] for i in range(self.d)]
        else:  # sherman_morrison_kalman: (D_0 + nu * q q^T)^{-1} u in O(d) time
            diag_d = [
                _clip(math.sqrt(self._sq_grad_ema[i] + 0.04), D_MIN_EIG, D_MAX_EIG)
                for i in range(self.d)
            ]
            q_norm = math.sqrt(sum(v * v for v in self._kalman_dir))
            q_vec = (
                [v / q_norm for v in self._kalman_dir]
                if q_norm > 1.0
                else list(self._kalman_dir)
            )
            nu_sm = 0.85  # 0 <= nu_sm <= 1.50 => D_k >= D_0 >= D_MIN_EIG * I
            w_u = [u[i] / diag_d[i] for i in range(self.d)]
            w_q = [q_vec[i] / diag_d[i] for i in range(self.d)]
            q_dot_wu = sum(q_vec[i] * w_u[i] for i in range(self.d))
            q_dot_wq = max(0.0, sum(q_vec[i] * w_q[i] for i in range(self.d)))
            sm_coeff = (nu_sm * q_dot_wu) / (1.0 + nu_sm * q_dot_wq)
            precond_u = [w_u[i] - sm_coeff * w_q[i] for i in range(self.d)]

        # 3. Bounded step schedule eta_k in [0, ETA_MAX]
        rm_eta = self.spec.eta_base / math.sqrt(k + 1.0)
        if self.spec.step_op == "robbins_monro":
            eta = _clip(rm_eta, 0.0, ETA_MAX)
        elif self.spec.step_op == "constant_floor":
            eta = _clip(max(self.spec.eta_floor, rm_eta), 0.0, ETA_MAX)
        else:  # surprise_adaptive
            shock = _clip(abs_adv / max(self._surprise_ema, 0.05), 0.0, 2.0) / 2.0
            eta = _clip(
                self.spec.eta_floor
                + (self.spec.eta_base - self.spec.eta_floor) * shock,
                0.0,
                ETA_MAX,
            )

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
            + eta * precond_u[i]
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
    theo_gamma0_l1 = 2.0 * d * EPS_MIN_SIMPLEX + (
        math.sqrt(d) * ETA_MAX * U_MAX_NORM
    ) / (2.0 * D_MIN_EIG)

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
            return StaticVerificationReport(
                False, max_l1, theo_gamma0_l1, min_w, False, "non-deterministic"
            )
        if any((not math.isfinite(x)) for x in w1):
            return StaticVerificationReport(
                False, max_l1, theo_gamma0_l1, min_w, True, "non-finite weight"
            )
        if abs(sum(w1) - 1.0) > 1e-9:
            return StaticVerificationReport(
                False, max_l1, theo_gamma0_l1, min_w, True, "simplex sum violated"
            )
        min_w = min(min_w, min(w1))
        if min_w < EPS_MIN_SIMPLEX - 1e-9:
            return StaticVerificationReport(
                False, max_l1, theo_gamma0_l1, min_w, True, "floor violated"
            )
        if abs(sum(l1.dual_coordinates)) > 1e-9:
            return StaticVerificationReport(
                False, max_l1, theo_gamma0_l1, min_w, True, "dual gauge violated"
            )
        step_l1 = sum(abs(a - b) for a, b in zip(w1, prev))
        max_l1 = max(max_l1, step_l1)
        if arch.operator.plasticity_op == "none" and step_l1 > theo_gamma0_l1 + 1e-9:
            return StaticVerificationReport(
                False,
                max_l1,
                theo_gamma0_l1,
                min_w,
                True,
                "exceeded Theorem-B Lipschitz bound",
            )

    return StaticVerificationReport(True, max_l1, theo_gamma0_l1, min_w, True, "ok")


# ── Theorem A: Task Regimes & Held-Out Learning-Capacity Vector ────────


@dataclass(frozen=True, slots=True)
class TaskEpisode:
    """One task ``tau`` with strictly disjoint adaptation steps and held-out eval targets."""

    regime_name: str
    adapt_targets: tuple[
        tuple[float, ...], ...
    ]  # K target simplex vectors for adaptation stream
    adapt_noise: tuple[tuple[float, ...], ...]  # observation perturbations
    eval_initial_target: tuple[float, ...]  # held-out target at step 0/K_1
    eval_final_target: tuple[float, ...]  # held-out target at step K
    transfer_target: tuple[float, ...]  # paired downstream transfer target
    step_costs: tuple[float, ...]  # normalized step costs c_k > 0


@dataclass(frozen=True, slots=True)
class EpisodeEvaluation:
    prior_score: float
    g_early: float
    g_total: float
    g_late: float
    g_transfer: float
    composite_utility: float
    capabilities: tuple[
        float, ...
    ]  # (adapt, transfer, retention, stability, efficiency)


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
    lambda_prior: float = 0.22,
    g_weights: tuple[float, float, float, float] = (0.25, 0.35, 0.15, 0.25),
) -> EpisodeEvaluation:
    """Evaluate ``arch`` on ``episode`` using Williams score-function rollouts and held-out targets.

    Uses capacity-normalized adaptation rates ``(R_K - R_0) / ((1 - 0.65 * R_0) * C)``
    together with ``lambda_prior = 0.22`` so Mode-2 prior improvements increase ``U``
    (preventing ``R_0`` sandbagging) while preserving full Mode-1 operator sensitivity.
    """
    learner = TotalSimplexLearner(arch.operator, arch.init_weights)
    k_total = len(episode.adapt_targets)
    k_early = max(1, k_total // 3)
    d = len(arch.init_weights)

    # Disjoint held-out evaluation BEFORE adaptation:
    r0_early = _alignment_reward(learner.weights, episode.eval_initial_target)
    r0_final = _alignment_reward(learner.weights, episode.eval_final_target)
    r0_prior_blend = 0.5 * (r0_early + r0_final)
    r_early_eval = r0_early
    oscillation_sum = 0.0
    action_scatter_sum = 0.0
    late_online_r_sum = 0.0
    late_count = max(1, k_total - k_early)
    pert_scale = 0.18 * _clip(arch.explore_temperature, 0.2, 2.5)

    for idx in range(k_total):
        target = episode.adapt_targets[idx]
        noise = episode.adapt_noise[idx]
        w_cur = learner.weights
        raw_action = [max(0.01, w_cur[j] + pert_scale * noise[j]) for j in range(d)]
        act_sum = sum(raw_action)
        c_action = [v / act_sum for v in raw_action]
        train_r = _alignment_reward(c_action, target)
        action_scatter_sum += sum(abs(a - b) for a, b in zip(c_action, w_cur))
        if idx >= k_early:
            late_online_r_sum += train_r

        w_next = learner.step(train_r, c_action)
        oscillation_sum += sum(abs(a - b) for a, b in zip(w_next, w_cur))
        if idx + 1 == k_early:
            r_early_eval = _alignment_reward(w_next, episode.eval_initial_target)

    w_final = learner.weights
    rk_final = _alignment_reward(w_final, episode.eval_final_target)
    rk_deployed = 0.82 * rk_final + 0.18 * (late_online_r_sum / late_count)
    rk_initial_retention = _alignment_reward(w_final, episode.eval_initial_target)
    g_transfer = _alignment_reward(w_final, episode.transfer_target)

    # Normalize step costs and remaining capacity gap (prevents R_0 sandbagging in Mode 2):
    norm_factor = float(max(1, k_total))
    gap_early = max(0.25, 1.0 - 0.65 * r0_early)
    gap_total = max(0.25, 1.0 - 0.65 * r0_final)
    cost_early = (
        sum(episode.step_costs[:k_early]) / max(1.0, float(k_early))
    ) * gap_early
    cost_total = (sum(episode.step_costs) / norm_factor) * gap_total
    cost_late = sum(episode.step_costs[k_early:]) / float(late_count)

    g_early = _psi_rate(r_early_eval - r0_early, cost_early)
    g_total = _psi_rate(rk_deployed - r0_final, cost_total)
    g_late = _psi_rate(rk_deployed - r_early_eval, cost_late)

    g_vec = (g_early, g_total, g_late, g_transfer)
    g_dot = sum(w * g for w, g in zip(g_weights, g_vec))
    utility = _clip(
        lambda_prior * r0_prior_blend + (1.0 - lambda_prior) * g_dot, 0.0, 1.0
    )

    mean_drift = oscillation_sum / max(1, k_total)
    mean_scatter = action_scatter_sum / max(1, k_total)
    stability = _clip(
        1.0 - 1.45 * mean_drift - 0.10 * max(0.0, mean_scatter - 0.45), 0.0, 1.0
    )
    retention = _clip(0.35 * rk_initial_retention + 0.65 * rk_final, 0.0, 1.0)
    efficiency = _clip(
        rk_deployed / max(0.5, sum(episode.step_costs) / norm_factor), 0.0, 1.0
    )
    capabilities = (g_total, g_transfer, retention, stability, efficiency)

    return EpisodeEvaluation(
        prior_score=r0_prior_blend,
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
        noise = tuple(
            tuple(rng.gauss(0.0, 1.0) for _ in range(self.dims))
            for _ in range(self.horizon)
        )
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
        rng = random.Random((seed_int * 2654435761 + stable_hash64(regime)) & 0xFFFFFFFFFFFFFFFF)
        a0 = self._archetypes[rng.randrange(len(self._archetypes))]
        a1 = self._archetypes[rng.randrange(len(self._archetypes))]
        if a1 == a0:
            a1 = self._archetypes[
                (self._archetypes.index(a0) + 1) % len(self._archetypes)
            ]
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
                interp = tuple(
                    (1.0 - alpha) * a0[j] + alpha * a1[j] for j in range(self.dims)
                )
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

    def sample_broadened_mixture(
        self,
        seed_int: int,
        *,
        gamma_0: float = 0.30,
    ) -> TaskEpisode:
        """Sample unlabeled task from ``Pi_0 = (1 - gamma_0) * P_0 + gamma_0 * nu`` (Theorem A).

        With probability ``1 - gamma_0`` draws from nominal stationary ``P_0``;
        with probability ``gamma_0`` draws from the broad shift measure ``nu``
        spanning abrupt switches, multi-switch shifts, and severe late shocks.
        """
        if not 0.0 <= gamma_0 <= 1.0:
            raise ValueError("gamma_0 must lie in [0, 1]")
        mix_rng = random.Random(
            (seed_int * 11400714819323198485 + 0x9E3779B9) & 0xFFFFFFFFFFFFFFFF
        )
        u_draw = mix_rng.random()
        if u_draw >= gamma_0:
            return self.sample_regime("stationary_specialist", seed_int)

        shift_bucket = mix_rng.randrange(4)
        if shift_bucket == 0:
            return self.sample_regime("abrupt_regime_switch", seed_int)
        if shift_bucket == 1:
            return self.sample_regime("multi_switch_nonstationary", seed_int)
        if shift_bucket == 2:
            return self.sample_regime("noisy_drifting_shift", seed_int)

        # Severe late-horizon shock in nu (tests tail-risk sensitivity on unlabeled streams):
        a0 = self._archetypes[mix_rng.randrange(len(self._archetypes))]
        a1 = self._archetypes[(self._archetypes.index(a0) + 2) % len(self._archetypes)]
        pivot = (self.horizon * 2) // 3
        targets = tuple(a0 if k < pivot else a1 for k in range(self.horizon))
        noise = tuple(
            tuple(mix_rng.gauss(0.0, 1.0) for _ in range(self.dims))
            for _ in range(self.horizon)
        )
        return TaskEpisode(
            regime_name="unlabeled_late_shock",
            adapt_targets=targets,
            adapt_noise=noise,
            eval_initial_target=a0,
            eval_final_target=a1,
            transfer_target=a1,
            step_costs=tuple(1.0 for _ in range(self.horizon)),
        )


# ── Theorem F: Exact Non-Asymptotic CVaR & KL-DRO Sandwich Estimators ──


def empirical_cvar_upper(utilities: Sequence[float], rho: float) -> float:
    """Exact Rockafellar-Uryasev empirical CVaR in ``[0, 1]`` on a mini-batch.

    Because ``CVaR_rho(U) = sup_{eta in [0, 1]} E[eta - (eta - U)_+ / (1 - rho)]``,
    the sample supremum satisfies ``E[empirical_cvar_upper(T_i)] >= J_{CVaR, rho}``
    non-asymptotically for every mini-batch size ``B >= 1`` by Jensen's inequality.
    """
    if not 0.0 < rho < 1.0:
        raise ValueError("cvar rho must lie in (0, 1)")
    if not utilities:
        return 0.0
    s = sorted(_clip(float(u), 0.0, 1.0) for u in utilities)
    b_len = len(s)
    tail_mass = 1.0 - rho
    k_star = max(1, min(b_len, math.ceil(tail_mass * b_len)))
    prefix_sum = sum(s[: k_star - 1]) / b_len
    rem_weight = tail_mass - (k_star - 1) / b_len
    val = (prefix_sum + rem_weight * s[k_star - 1]) / tail_mass
    return _clip(val, 0.0, 1.0)


def cvar_dual_lower(utilities: Sequence[float], eta_dual: float, rho: float) -> float:
    """Linear dual lower-bound average ``phi_low(U; eta_dual)`` for fixed ``G_t``-measurable ``eta_dual``."""
    if not 0.0 < rho < 1.0:
        raise ValueError("cvar rho must lie in (0, 1)")
    if not utilities:
        return 0.0
    eta = _clip(float(eta_dual), 1e-3, 1.0)
    inv_tail = 1.0 / (1.0 - rho)
    acc = 0.0
    for u_raw in utilities:
        u = _clip(float(u_raw), 0.0, 1.0)
        shortfall = eta - u if eta > u else 0.0
        acc += eta - inv_tail * shortfall
    return acc / len(utilities)


def estimate_cvar_dual_eta(utilities: Sequence[float], rho: float) -> float:
    """Estimate ``G_t``-measurable ``eta^*`` (the ``(1 - rho)``-quantile) on Stage-1 data."""
    if not utilities:
        return 0.5
    s = sorted(_clip(float(u), 0.0, 1.0) for u in utilities)
    idx = max(0, min(len(s) - 1, math.ceil((1.0 - rho) * len(s)) - 1))
    return _clip(s[idx], 1e-3, 1.0)


def _kl_dual_obj_and_grad(
    sorted_u: Sequence[float], beta: float, rho: float
) -> tuple[float, float]:
    """Evaluate concave ``g(beta) = -beta * ln((1/B) sum exp(-u_b / beta)) - beta * rho`` and ``g'(beta)``."""
    u_min = sorted_u[0]
    # Shift by -u_min / beta <= 0 to prevent exp overflow for arbitrarily small beta > 0:
    exps = [math.exp(-(u - u_min) / beta) for u in sorted_u]
    z_sum = sum(exps)
    b_len = float(len(sorted_u))
    log_mean = -u_min / beta + math.log(z_sum / b_len)
    val = -beta * log_mean - beta * rho
    weighted_u = sum(u * w for u, w in zip(sorted_u, exps)) / z_sum
    # Derivative d/dbeta [-beta ln E[exp(-U/beta)] - beta rho] = -ln E[exp(-U/beta)] - E_tilted[U]/beta - rho
    grad = -log_mean - (weighted_u / beta) - rho
    return val, grad


def empirical_kl_dro_upper(utilities: Sequence[float], rho: float) -> float:
    """Deterministic upper envelope on ``sup_{beta > 0} g_B(beta)`` in ``[0, 1]`` (zero grid gap).

    By convexity of ``-ln(.)`` and ``E[sup_beta] >= sup_beta E[.]``, satisfies
    ``E[empirical_kl_dro_upper(T_i)] >= J_{KL, rho}`` non-asymptotically for all ``B >= 1``.
    """
    if rho <= 0.0:
        raise ValueError("kl rho must be > 0")
    if not utilities:
        return 0.0
    s = sorted(_clip(float(u), 0.0, 1.0) for u in utilities)
    u_min = s[0]
    u_max = s[-1]
    if u_max - u_min <= 1e-12:
        return u_min

    lo = 1e-5
    hi = max(1e-4, 1.0 / rho)
    val_lo, grad_lo = _kl_dual_obj_and_grad(s, lo, rho)
    if grad_lo <= 0.0:
        # Concave g has g' <= 0 on [lo, inf); on (0, lo], g(beta) <= u_min + beta * max(0, ln B - rho):
        left_cap = u_min + lo * max(0.0, math.log(len(s)) - rho)
        return _clip(max(left_cap, val_lo), 0.0, 1.0)

    val_hi, grad_hi = _kl_dual_obj_and_grad(s, hi, rho)
    if grad_hi >= 0.0:
        # g concave and nondecreasing on [lo, hi] => sup_{[lo,hi]} g = g(hi). For beta >= hi,
        # Jensen gives -beta ln E[exp(-U/beta)] <= E[U], so g(beta) <= mean(U) - hi * rho.
        mean_u = sum(s) / len(s)
        return _clip(max(val_hi, mean_u - hi * rho), 0.0, 1.0)

    for _ in range(40):
        mid = 0.5 * (lo + hi)
        _, grad_mid = _kl_dual_obj_and_grad(s, mid, rho)
        if grad_mid > 0.0:
            lo = mid
            grad_lo = grad_mid
        else:
            hi = mid

    val_l, grad_l = _kl_dual_obj_and_grad(s, lo, rho)
    val_r, _ = _kl_dual_obj_and_grad(s, hi, rho)
    # Exact concave tangent upper bound over [lo, hi] eliminates discretization error:
    upper_env = max(val_l, val_r) + max(0.0, grad_l) * (hi - lo)
    return _clip(upper_env, 0.0, 1.0)


def kl_dro_fenchel_lower(
    utilities: Sequence[float],
    beta_dual: float,
    eta_dual: float,
    rho: float,
) -> float:
    """Ben-Tal Fenchel-Legendre linear lower-bound average ``psi_KL(U; beta, eta)``."""
    if beta_dual <= 0.0 or rho <= 0.0:
        raise ValueError("beta_dual and rho must be > 0")
    if not utilities:
        return 0.0
    eta = _clip(float(eta_dual), 0.0, 1.0)
    acc = 0.0
    for u_raw in utilities:
        u = _clip(float(u_raw), 0.0, 1.0)
        acc += (
            eta + beta_dual * (1.0 - rho) - beta_dual * math.exp((eta - u) / beta_dual)
        )
    return acc / len(utilities)


def estimate_kl_dual_params(
    utilities: Sequence[float],
    rho: float,
    *,
    incumbent_utilities: Sequence[float] | None = None,
    beta_min: float = 0.22,
    beta_max: float = 3.5,
) -> tuple[float, float]:
    """Select ``G_t``-measurable ``(beta, eta)`` maximizing expected ONS signal-to-span ratio.

    Because Ben-Tal's Fenchel lower bound ``E[psi_KL(U; beta, eta) | G_t] <= J_{KL, rho}``
    holds for EVERY ``beta > 0, eta in [0, 1]``, selecting ``beta`` on Stage-1 data
    to trade off dual tightness against deterministic ``[lo_tr, hi_tr]`` range
    preserves exact Stage-2 Ville validity while maximizing finite-sample power.
    """
    if not utilities:
        return (0.80, 0.50)
    s = sorted(_clip(float(u), 0.0, 1.0) for u in utilities)
    u_min = s[0]
    ref_up = (
        empirical_kl_dro_upper(incumbent_utilities, rho)
        if incumbent_utilities
        else max(0.0, sum(s) / len(s) - 0.05)
    )

    best_pair = (0.60, 0.50)
    best_snr = -1e9
    n_grid = 28
    for idx in range(n_grid):
        frac = idx / (n_grid - 1)
        beta = beta_min * ((beta_max / beta_min) ** frac)
        z_mean = sum(math.exp(-(u - u_min) / beta) for u in s) / len(s)
        eta = _clip(u_min - beta * math.log(z_mean), 0.0, 1.0)
        low_mean = kl_dro_fenchel_lower(s, beta, eta, rho)
        a_cand = eta + beta * (1.0 - rho) - beta * math.exp(eta / beta)
        b_cand = eta + beta * (1.0 - rho) - beta * math.exp((eta - 1.0) / beta)
        span = max(b_cand, 1e-3) - (a_cand - 1.0)
        snr = (low_mean - ref_up) / max(span, 1e-6)
        if snr > best_snr:
            best_snr = snr
            best_pair = (beta, eta)
    return best_pair


# ── Theorem E: Resolution Horizon & Stagnation Taxonomy ────────────────


def resolution_horizon(delta_transfer_t: float, max_confirm_samples: int) -> float:
    """Minimum detectable minimax improvement ``Theta(sqrt(ln(1/delta_t) / N_max))`` (Theorem E)."""
    if delta_transfer_t <= 0.0 or max_confirm_samples < 1:
        return 1.0
    return math.sqrt(
        (2.0 * math.log(1.0 / delta_transfer_t)) / float(max_confirm_samples)
    )


def classify_stagnation(
    *,
    observed_explore_gain: float,
    min_barrier_margin: float,
    delta_transfer_t: float,
    max_confirm_samples: int,
    transfer_certified: bool | None = None,
    barriers_certified: bool | None = None,
) -> str:
    """Classify non-promotion cause per Theorem E's taxonomy.

    ``min_barrier_margin`` is the minimum over ``j`` of the MEAN paired barrier margin
    ``mean_i b_{t,j,i}`` observed during confirmation. When the caller reports which
    test failed, a barrier failure with clearly positive mean margin is a sample-complexity
    wall on the barrier process, not a saturated (active) constraint.
    """
    res_wall = resolution_horizon(delta_transfer_t, max_confirm_samples)
    if barriers_certified is False:
        if min_barrier_margin <= 0.015:
            return "barrier_saturation"
        if transfer_certified is not False:
            return "barrier_sample_complexity_wall"
    elif barriers_certified is None and min_barrier_margin <= 0.015:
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
    floor_e_max: list[float]
    confirm_minimax_gain: float
    resolution_wall: float
    diagnosis: str
    prev_cert_digest: str
    ambiguity_mode: AmbiguityMode = "polytopic"
    ambiguity_rho: float = 0.0
    cert_digest: str = ""

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


class ImmutableVerifierV0:
    """Trusted Verification Boundary ``V_0`` enforcing Theorems B, C, D, F, and 1*.

    Holds its own private confirmation RNG, capability floors ``c_min``, barrier
    contraction rates ``kappa``, summable ``delta_t`` schedule, ambiguity set
    specification ``(ambiguity_mode, ambiguity_rho)``, and hash-chained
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
        ambiguity_mode: AmbiguityMode = "polytopic",
        ambiguity_rho: float = 0.25,
        mixture_gamma: float = 0.30,
        minibatch_size: int = 12,
        adaptive_horizon: bool = False,
        hard_max_confirm_samples: int = 640,
    ) -> None:
        if not 0.0 < total_delta < 1.0:
            raise ValueError("total_delta must be in (0, 1)")
        if not 0.0 < transfer_budget_share < 1.0:
            raise ValueError("transfer_budget_share must be in (0, 1)")
        if len(capability_floors) != len(barrier_kappas):
            raise ValueError("capability_floors and barrier_kappas length mismatch")
        if ambiguity_mode not in ("polytopic", "cvar", "kl", "nominal"):
            raise ValueError(f"unsupported ambiguity_mode: {ambiguity_mode!r}")
        if ambiguity_mode == "cvar" and not (0.0 < ambiguity_rho < 1.0):
            raise ValueError("cvar ambiguity_rho must be in (0, 1)")
        if ambiguity_mode == "kl" and ambiguity_rho <= 0.0:
            raise ValueError("kl ambiguity_rho must be > 0")
        self._family = task_family
        self._floors = capability_floors
        self._kappas = barrier_kappas
        self._total_delta = total_delta
        self._transfer_share = transfer_budget_share
        self._max_samples = max(10, int(max_confirm_samples))
        self.adaptive_horizon: bool = bool(adaptive_horizon)
        self._hard_max_samples: int = max(self._max_samples, int(hard_max_confirm_samples))
        self._confirm_rng = random.Random(confirm_seed)
        self.ambiguity_mode: AmbiguityMode = ambiguity_mode
        self.ambiguity_rho: float = (
            0.0 if ambiguity_mode in ("polytopic", "nominal") else float(ambiguity_rho)
        )
        self.mixture_gamma: float = float(mixture_gamma)
        self.minibatch_size: int = max(4, int(minibatch_size))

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

    @property
    def capability_floors(self) -> tuple[float, ...]:
        """Read-only barrier floors ``c^min`` (Stage 1 may read, never write)."""
        return tuple(self._floors)

    @property
    def barrier_kappas(self) -> tuple[float, ...]:
        """Read-only barrier contraction rates ``kappa``."""
        return tuple(self._kappas)

    def upcoming_budgets(self) -> tuple[float, float, int]:
        """Read-only ``(delta_transfer, delta_per_barrier, N_max_cap)`` for generation ``t + 1``."""
        t = self._generation + 1
        delta_total = (6.0 * self._total_delta) / ((math.pi ** 2) * (t ** 2))
        cap = self._hard_max_samples if self.adaptive_horizon else self._max_samples
        return (
            self._transfer_share * delta_total,
            ((1.0 - self._transfer_share) * delta_total) / len(self._floors),
            cap,
        )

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
        witness_regime: str = "abrupt_regime_switch",
        mode: PromotionMode = "operator",
        observed_explore_gain: float = 0.0,
        cvar_dual_eta: float | None = None,
        kl_dual_params: tuple[float, float] | None = None,
        requested_confirm_samples: int | None = None,
        custom_evaluator: Callable[[ArchitectureSpec, TaskEpisode], EpisodeEvaluation]
        | None = None,
    ) -> GenerationCertificate:
        """Execute Stage-2 independent confirmation (Unified Theorem 1* + Theorems F & G)."""
        incumbent = self.incumbent
        if requested_confirm_samples is not None and self.adaptive_horizon:
            step_cap = max(20, min(self._hard_max_samples, int(requested_confirm_samples)))
        else:
            step_cap = self._max_samples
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
        delta_total = (6.0 * self._total_delta) / ((math.pi**2) * (t**2))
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
                floor_e_max=[1.0] * m_dims,
                confirm_minimax_gain=0.0,
                diagnosis=f"static_rejected:{static_rep.reason}",
            )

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
            barrier_procs.append(
                BettingEProcess(
                    null_risk=alpha_bar_j,
                    delta=delta_per_barrier,
                )
            )

        # The contraction margin above is vacuous as a floor guarantee when the
        # incumbent sits below c_min, so the candidate's own level is tested too.
        floor_procs = [
            BettingEProcess(null_risk=self._floors[j], delta=delta_per_barrier)
            for j in range(m_dims)
        ]

        bar_sums = [0.0] * m_dims
        samples = 0

        def _update_barriers(ev_cand: EpisodeEvaluation, ev_inc: EpisodeEvaluation) -> None:
            for j in range(m_dims):
                c_min = self._floors[j]
                h_new = ev_cand.capabilities[j] - c_min
                h_old = ev_inc.capabilities[j] - c_min
                b_val = h_new - (1.0 - self._kappas[j]) * h_old
                bar_sums[j] += b_val
                lo_j, span_j = barrier_bounds[j]
                barrier_procs[j].update(_clip((b_val - lo_j) / span_j, 0.0, 1.0))
                floor_procs[j].update(_clip(ev_cand.capabilities[j], 0.0, 1.0))

        def _barriers_certified() -> bool:
            return all(bp.rejected for bp in barrier_procs) and all(
                fp.rejected for fp in floor_procs
            )

        if self.ambiguity_mode == "polytopic":
            # Theorem D: R parallel ONS BettingEProcess instances (no 1/R Bonferroni penalty!)
            transfer_procs = {
                r: BettingEProcess(null_risk=0.50, delta=delta_transfer)
                for r in regimes
            }
            regime_u_sums = {r: 0.0 for r in regimes}
            inc_witness_sum = 0.0

            for step_idx in range(1, step_cap + 1):
                samples = step_idx
                seed_i = self._confirm_rng.getrandbits(62)

                anc_ep = self._family.sample_anchor(self._confirm_rng)
                _update_barriers(eval_fn(candidate, anc_ep), eval_fn(incumbent, anc_ep))

                witness_ep = self._family.sample_regime(witness_regime, seed_i)
                u_inc_witness = eval_fn(incumbent, witness_ep).composite_utility
                inc_witness_sum += u_inc_witness

                for r in regimes:
                    ep_r = (
                        witness_ep
                        if r == witness_regime
                        else self._family.sample_regime(r, seed_i)
                    )
                    u_cand_r = eval_fn(candidate, ep_r).composite_utility
                    regime_u_sums[r] += u_cand_r
                    d_val = _clip(0.5 * (1.0 + u_cand_r - u_inc_witness), 0.0, 1.0)
                    transfer_procs[r].update(d_val)

                if all(p.rejected for p in transfer_procs.values()) and _barriers_certified():
                    break

            transfer_ok = all(p.rejected for p in transfer_procs.values())
            regime_e_max = {
                r: round(p.max_wealth, 6) for r, p in transfer_procs.items()
            }
            min_cand_regime = min(regime_u_sums[r] / max(1, samples) for r in regimes)
            confirm_gain = min_cand_regime - (inc_witness_sum / max(1, samples))
        else:
            # Theorem F: Unlabeled broadened mixture Pi_0 under nominal, CVaR, or KL-DRO
            # Pre-confirmation burn-in ONLY if caller omitted Stage-1 dual witness
            # (strictly measurable BEFORE step 1 of BettingEProcess!):
            eta_cvar = cvar_dual_eta
            kl_pair = kl_dual_params
            if self.ambiguity_mode == "cvar" and eta_cvar is None:
                pre_u = [
                    eval_fn(
                        candidate,
                        self._family.sample_broadened_mixture(
                            self._confirm_rng.getrandbits(62),
                            gamma_0=self.mixture_gamma,
                        ),
                    ).composite_utility
                    for _ in range(24)
                ]
                eta_cvar = estimate_cvar_dual_eta(pre_u, self.ambiguity_rho)
            elif self.ambiguity_mode == "kl" and kl_pair is None:
                pre_seeds = [self._confirm_rng.getrandbits(62) for _ in range(28)]
                pre_u = [
                    eval_fn(
                        candidate,
                        self._family.sample_broadened_mixture(
                            ps, gamma_0=self.mixture_gamma
                        ),
                    ).composite_utility
                    for ps in pre_seeds
                ]
                pre_inc = [
                    eval_fn(
                        incumbent,
                        self._family.sample_broadened_mixture(
                            ps, gamma_0=self.mixture_gamma
                        ),
                    ).composite_utility
                    for ps in pre_seeds
                ]
                kl_pair = estimate_kl_dual_params(
                    pre_u, self.ambiguity_rho, incumbent_utilities=pre_inc
                )

            if self.ambiguity_mode == "nominal":
                lo_tr, span_tr, alpha_tr = -1.0, 2.0, 0.50
                witness_label = "pi0_nominal"
            elif self.ambiguity_mode == "cvar":
                eta_fixed = _clip(float(eta_cvar or 0.5), 1e-3, 1.0)
                lo_tr = (
                    -(self.ambiguity_rho / (1.0 - self.ambiguity_rho)) * eta_fixed - 1.0
                )
                hi_tr = eta_fixed
                span_tr = hi_tr - lo_tr
                alpha_tr = (-lo_tr) / span_tr
                witness_label = f"pi0_cvar_eta={eta_fixed:.4f}"
            else:  # "kl"
                beta_fixed, eta_fixed = kl_pair or (1.0, 0.5)
                beta_fixed = max(0.20, float(beta_fixed))
                eta_fixed = _clip(float(eta_fixed), 0.0, 1.0)
                a_cand = (
                    eta_fixed
                    + beta_fixed * (1.0 - self.ambiguity_rho)
                    - beta_fixed * math.exp(eta_fixed / beta_fixed)
                )
                b_cand = (
                    eta_fixed
                    + beta_fixed * (1.0 - self.ambiguity_rho)
                    - beta_fixed * math.exp((eta_fixed - 1.0) / beta_fixed)
                )
                lo_tr = a_cand - 1.0
                hi_tr = max(b_cand, 1e-3)
                span_tr = hi_tr - lo_tr
                alpha_tr = (-lo_tr) / span_tr
                witness_label = f"pi0_kl_b={beta_fixed:.3f}_e={eta_fixed:.3f}"

            witness_regime = witness_label
            sandwich_proc = BettingEProcess(
                null_risk=alpha_tr,
                delta=delta_transfer,
            )
            diff_sum = 0.0
            b_size = 1 if self.ambiguity_mode == "nominal" else self.minibatch_size

            for step_idx in range(1, step_cap + 1):
                samples = step_idx
                anc_ep = self._family.sample_anchor(self._confirm_rng)
                _update_barriers(eval_fn(candidate, anc_ep), eval_fn(incumbent, anc_ep))

                u_cand_batch: list[float] = []
                u_inc_batch: list[float] = []
                for _ in range(b_size):
                    s_b = self._confirm_rng.getrandbits(62)
                    ep_b = self._family.sample_broadened_mixture(
                        s_b, gamma_0=self.mixture_gamma
                    )
                    u_cand_batch.append(eval_fn(candidate, ep_b).composite_utility)
                    u_inc_batch.append(eval_fn(incumbent, ep_b).composite_utility)

                if self.ambiguity_mode == "nominal":
                    d_raw = u_cand_batch[0] - u_inc_batch[0]
                elif self.ambiguity_mode == "cvar":
                    low_c = cvar_dual_lower(u_cand_batch, eta_fixed, self.ambiguity_rho)
                    up_i = empirical_cvar_upper(u_inc_batch, self.ambiguity_rho)
                    d_raw = low_c - up_i
                else:  # "kl"
                    low_c = kl_dro_fenchel_lower(
                        u_cand_batch, beta_fixed, eta_fixed, self.ambiguity_rho
                    )
                    up_i = empirical_kl_dro_upper(u_inc_batch, self.ambiguity_rho)
                    d_raw = low_c - up_i

                diff_sum += d_raw
                y_tr = _clip((d_raw - lo_tr) / span_tr, 0.0, 1.0)
                sandwich_proc.update(y_tr)

                if sandwich_proc.rejected and _barriers_certified():
                    break

            transfer_ok = sandwich_proc.rejected
            regime_e_max = {self.ambiguity_mode: round(sandwich_proc.max_wealth, 6)}
            confirm_gain = diff_sum / max(1, samples)

        barriers_ok = _barriers_certified()
        promoted = transfer_ok and barriers_ok

        if promoted:
            self._history.append(candidate)
            diagnosis = "promoted_certified"
        else:
            diagnosis = classify_stagnation(
                observed_explore_gain=observed_explore_gain,
                min_barrier_margin=min(bar_sums[j] / max(1, samples) for j in range(m_dims)),
                transfer_certified=transfer_ok,
                barriers_certified=barriers_ok,
                delta_transfer_t=delta_transfer,
                max_confirm_samples=step_cap,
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
            regime_e_max=regime_e_max,
            barrier_e_max=[round(bp.max_wealth, 6) for bp in barrier_procs],
            floor_e_max=[round(fp.max_wealth, 6) for fp in floor_procs],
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
        floor_e_max: list[float],
        confirm_minimax_gain: float,
        diagnosis: str,
    ) -> GenerationCertificate:
        res_wall = round(resolution_horizon(delta_transfer, self._max_samples), 6)
        body = {
            "ambiguity_mode": self.ambiguity_mode,
            "ambiguity_rho": round(self.ambiguity_rho, 6),
            "barrier_e_max": barrier_e_max,
            "barriers_certified": barriers_certified,
            "candidate_digest": candidate.digest(),
            "candidate_operator": candidate.operator.spec_id(),
            "confirm_minimax_gain": confirm_minimax_gain,
            "delta_per_barrier": delta_per_barrier,
            "delta_total": delta_total,
            "delta_transfer": delta_transfer,
            "diagnosis": diagnosis,
            "floor_e_max": floor_e_max,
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
    selected_architecture: ArchitectureSpec | None = None
    cvar_dual_eta: float | None = None
    kl_dual_params: tuple[float, float] | None = None
    barrier_screen_margin: float | None = None


# Stage-1 certifiability screen: ONS finite-sample regret slack multiplying the capped-Kelly
# sample estimate. A proposal heuristic (G_t-measurable), NOT a Stage-2 certification level.
BARRIER_SCREEN_SLACK = 1.15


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
        self,
        incumbent_op: BregmanOperatorSpec,
        failure_signature: str,
        *,
        pool_size: int = 12,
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
            if failure_signature
            in ("nonstationary_plasticity_freeze", "uncentered_credit_assignment")
            else SIGNAL_OPS
        )

        for sig_op in prioritized_signals:
            for step_op in prioritized_steps:
                for plast_op in ("surprise_homeostasis", "fixed_decay", "none"):
                    for prec_op in (
                        "adagrad_rms",
                        "identity",
                        "fisher_clamped",
                        "sherman_morrison_kalman",
                    ):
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
            BregmanOperatorSpec(
                "natural_score",
                "adagrad_rms",
                "surprise_adaptive",
                "surprise_homeostasis",
            ),
            BregmanOperatorSpec(
                "momentum_score",
                "adagrad_rms",
                "constant_floor",
                "surprise_homeostasis",
            ),
            BregmanOperatorSpec(
                "optimistic_score", "fisher_clamped", "surprise_adaptive", "fixed_decay"
            ),
            BregmanOperatorSpec("natural_score", "identity", "constant_floor", "none"),
            BregmanOperatorSpec(
                "natural_score",
                "sherman_morrison_kalman",
                "surprise_adaptive",
                "surprise_homeostasis",
            ),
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

    def _explore_detail(
        self, arch: ArchitectureSpec, seeds: Sequence[int]
    ) -> tuple[float, dict[str, list[float]]]:
        """Explore score plus per-regime CRN-coupled utilities (polytopic mode only)."""
        if self.verifier.ambiguity_mode != "polytopic":
            return self._evaluate_explore_functional(arch, seeds), {}
        per = {
            r: [
                evaluate_architecture_episode(arch, self.task_family.sample_regime(r, s)).composite_utility
                for s in seeds
            ]
            for r in self.task_family.REGIMES
        }
        return min(sum(v) / len(v) for v in per.values()), per

    def _transfer_screen(self, per_regime: dict[str, list[float]], inc_witness: Sequence[float]) -> float:
        """Theorem-E' capped-Kelly certifiability margin for the R intersection-union transfer
        processes ``d_r = (1 + U(A', tau_r) - U(A, tau_witness)) / 2`` (null 1/2, bet cap 1)."""
        if not per_regime:
            return math.inf
        delta_tr, _, n_max = self.verifier.upcoming_budgets()
        log_thr = math.log(1.0 / delta_tr)
        worst = math.inf
        for us in per_regime.values():
            diffs = [u - w for u, w in zip(us, inc_witness)]
            n = len(diffs)
            mean = sum(diffs) / n
            var = max(1e-8, sum((x - mean) ** 2 for x in diffs) / max(1, n - 1))
            if mean <= 0.0:
                worst = min(worst, -1.0 + mean)
                continue
            d_y, s2_y = mean / 2.0, var / 4.0
            lam = min(1.0, d_y / (s2_y + d_y * d_y))
            growth = lam * d_y - 0.5 * lam * lam * (s2_y + d_y * d_y)
            worst = min(worst, 1.0 - BARRIER_SCREEN_SLACK * log_thr / max(growth, 1e-9) / n_max)
        return worst

    def _evaluate_explore_functional(
        self, arch: ArchitectureSpec, seeds: Sequence[int]
    ) -> float:
        mode_amb = self.verifier.ambiguity_mode
        if mode_amb == "polytopic":
            per_regime = []
            for r in self.task_family.REGIMES:
                vals = [
                    evaluate_architecture_episode(
                        arch, self.task_family.sample_regime(r, s)
                    ).composite_utility
                    for s in seeds
                ]
                per_regime.append(sum(vals) / len(vals))
            return min(per_regime)

        vals = [
            evaluate_architecture_episode(
                arch,
                self.task_family.sample_broadened_mixture(
                    s, gamma_0=self.verifier.mixture_gamma
                ),
            ).composite_utility
            for s in seeds
        ]
        if mode_amb == "nominal":
            return sum(vals) / len(vals)
        if mode_amb == "cvar":
            return empirical_cvar_upper(vals, self.verifier.ambiguity_rho)
        return empirical_kl_dro_upper(vals, self.verifier.ambiguity_rho)

    def _estimate_stage1_dual_witnesses(
        self, cand_arch: ArchitectureSpec, inc_arch: ArchitectureSpec, n_cal: int = 36
    ) -> tuple[float | None, tuple[float, float] | None]:
        mode_amb = self.verifier.ambiguity_mode
        if mode_amb not in ("cvar", "kl"):
            return (None, None)
        cal_seeds = [self._explore_rng.getrandbits(60) for _ in range(n_cal)]
        cal_u = [
            evaluate_architecture_episode(
                cand_arch,
                self.task_family.sample_broadened_mixture(
                    s_c, gamma_0=self.verifier.mixture_gamma
                ),
            ).composite_utility
            for s_c in cal_seeds
        ]
        if mode_amb == "cvar":
            return (estimate_cvar_dual_eta(cal_u, self.verifier.ambiguity_rho), None)
        inc_u = [
            evaluate_architecture_episode(
                inc_arch,
                self.task_family.sample_broadened_mixture(
                    s_c, gamma_0=self.verifier.mixture_gamma
                ),
            ).composite_utility
            for s_c in cal_seeds
        ]
        return (
            None,
            estimate_kl_dual_params(
                cal_u, self.verifier.ambiguity_rho, incumbent_utilities=inc_u
            ),
        )

    def select_candidate_stage1(
        self,
        incumbent: ArchitectureSpec,
        *,
        ids_budget: int = 36,
        pool_size: int = 10,
        mode: PromotionMode = "operator",
    ) -> Stage1DiscoveryReport:
        """Run Stage-1 diagnosis, cost-sensitive IDS screening, ``2^k`` coalition ablation, and optional Mode-2 co-design."""
        sig, witness_regime, inc_regime_means = self.diagnose_incumbent(incumbent)
        pool = self.synthesize_candidates(incumbent.operator, sig, pool_size=pool_size)

        posteriors = [_CandidatePosterior(spec=op) for op in pool]
        obs_noise_var = 0.01
        amb = self.verifier.ambiguity_mode

        # Warm-start 1 rollout each, then allocate via Information Ratio Psi = Delta^2 / I:
        for step in range(ids_budget):
            seed = self._explore_rng.getrandbits(60)
            if step < len(posteriors):
                chosen = posteriors[step]
            else:
                best_ucb = max(
                    p.mean + 1.65 * math.sqrt(p.variance) for p in posteriors
                )
                chosen = min(
                    posteriors,
                    key=lambda p: (max(1e-4, best_ucb - p.mean) ** 2)
                    / max(1e-9, 0.5 * math.log(1.0 + p.variance / obs_noise_var)),
                )
            cand_arch = ArchitectureSpec(
                init_weights=incumbent.init_weights,
                operator=chosen.spec,
                explore_temperature=incumbent.explore_temperature,
            )
            if amb == "polytopic":
                r_pick = (
                    witness_regime
                    if step % 2 == 0
                    else self.task_family.REGIMES[step % len(self.task_family.REGIMES)]
                )
                ep = self.task_family.sample_regime(r_pick, seed)
            else:
                ep = self.task_family.sample_broadened_mixture(
                    seed, gamma_0=self.verifier.mixture_gamma
                )
            u = evaluate_architecture_episode(cand_arch, ep).composite_utility
            chosen.update(u)

        top_raw = max(
            posteriors, key=lambda p: p.mean - 0.5 * math.sqrt(p.variance)
        ).spec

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
        eval_n = 12 if amb == "polytopic" else 28
        ablation_seeds = [self._explore_rng.getrandbits(60) for _ in range(eval_n)]

        k = len(diff_slots)
        coalition_scores: dict[int, float] = {}
        coalition_specs: dict[int, BregmanOperatorSpec] = {}
        coalition_detail: dict[int, dict[str, list[float]]] = {}
        for mask in range(1 << k):
            vals = list(inc_vals)
            for bit_pos, slot_idx in enumerate(diff_slots):
                if (mask >> bit_pos) & 1:
                    vals[slot_idx] = top_vals[slot_idx]
            spec_m = BregmanOperatorSpec(
                signal_op=vals[0],  # type: ignore[arg-type]
                preconditioner_op=vals[1],  # type: ignore[arg-type]
                step_op=vals[2],  # type: ignore[arg-type]
                plasticity_op=vals[3],  # type: ignore[arg-type]
            )
            arch_m = ArchitectureSpec(
                init_weights=incumbent.init_weights,
                operator=spec_m,
                explore_temperature=incumbent.explore_temperature,
            )
            coalition_specs[mask] = spec_m
            coalition_scores[mask], coalition_detail[mask] = self._explore_detail(
                arch_m, ablation_seeds
            )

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
                phi += weight * (
                    coalition_scores[mask | (1 << bit_pos)] - coalition_scores[mask]
                )
            shapley[slot_names[slot_idx]] = round(phi, 6)

        # Certifiability-aware proposal (Proposition P: soundness of Theorem 1* is invariant to
        # any G_t-measurable proposal rule, so this can only change liveness, never validity).
        # Key: maximize J among candidates predicted jointly certifiable (transfer + barriers,
        # Theorem E' capped-Kelly rates); if none, maximize the weakest predicted margin.
        anchors = [self.task_family.sample_anchor(self._explore_rng) for _ in range(16)]
        inc_caps = [evaluate_architecture_episode(incumbent, ep).capabilities for ep in anchors]
        inc_wit_ablation = coalition_detail.get(0, {}).get(witness_regime, [])

        def _margin(
            arch: ArchitectureSpec, detail: dict[str, list[float]], inc_wit: Sequence[float]
        ) -> float:
            bar = self._barrier_screen(arch, inc_caps, anchors)
            tr = self._transfer_screen(detail, inc_wit) if inc_wit else math.inf
            return min(bar, tr)

        def _key(margin: float, score: float) -> tuple[bool, float]:
            if margin <= -1.0:
                return (False, margin)
            penalty = 0.0 if margin >= 0.0 else 0.01 * (-margin)
            return (True, score - penalty)

        # Mode 1 excludes the empty coalition; Mode 2 admits it so outer co-design can
        # refine (init_weights, eta_*, explore_temperature) around the incumbent operator.
        candidate_masks = (
            list(range(0, 1 << k))
            if mode == "architecture"
            else ([m for m in range(1, 1 << k)] or [0])
        )
        mask_margin: dict[int, float] = {}
        for m in candidate_masks:
            mask_margin[m] = _margin(
                ArchitectureSpec(
                    init_weights=incumbent.init_weights,
                    operator=coalition_specs[m],
                    explore_temperature=incumbent.explore_temperature,
                ),
                coalition_detail[m],
                inc_wit_ablation,
            )
        best_mask = max(
            candidate_masks,
            key=lambda m: _key(mask_margin[m], coalition_scores[m] - 0.001 * bin(m).count("1")),
        )
        chosen_spec = coalition_specs[best_mask]
        inc_score = coalition_scores.get(0, min(inc_regime_means.values()))
        best_arch = ArchitectureSpec(
            init_weights=incumbent.init_weights,
            operator=chosen_spec,
            explore_temperature=incumbent.explore_temperature,
        )
        best_score = coalition_scores[best_mask]
        best_margin = mask_margin[best_mask]

        if mode == "architecture":
            # Mode 2: Jointly co-optimize (init_weights, operator hyperparams, explore_temperature)
            d_dim = len(incumbent.init_weights)
            uniform_prior = tuple(1.0 / d_dim for _ in range(d_dim))
            # Empirical archetype centroid from exploration tasks:
            centroid_raw = [0.0] * d_dim
            for _ in range(12):
                s_c = self._explore_rng.getrandbits(60)
                ep_c = self.task_family.sample_broadened_mixture(s_c, gamma_0=0.50)
                for j in range(d_dim):
                    centroid_raw[j] += 0.5 * (
                        ep_c.eval_initial_target[j] + ep_c.eval_final_target[j]
                    )
            c_tot = sum(centroid_raw)
            emp_centroid = tuple(max(EPS_MIN_SIMPLEX, v / c_tot) for v in centroid_raw)
            emp_sum = sum(emp_centroid)
            emp_centroid = tuple(v / emp_sum for v in emp_centroid)
            blended_prior = tuple(
                0.5 * a + 0.5 * b for a, b in zip(incumbent.init_weights, uniform_prior)
            )
            b_sum = sum(blended_prior)
            blended_prior = tuple(v / b_sum for v in blended_prior)

            prior_choices = [
                incumbent.init_weights,
                uniform_prior,
                blended_prior,
                emp_centroid,
            ]
            eta_choices = [
                (chosen_spec.eta_base, chosen_spec.eta_floor),
                (1.10, 0.42),
                (0.95, 0.35),
            ]
            temp_choices = [incumbent.explore_temperature, 1.00, 1.25, 1.50]

            arch_seeds = [
                self._explore_rng.getrandbits(60) for _ in range(max(16, eval_n))
            ]
            inc_arch_score, inc_detail = self._explore_detail(incumbent, arch_seeds)
            inc_wit_arch = inc_detail.get(witness_regime, [])
            best_arch_score, best_detail = self._explore_detail(best_arch, arch_seeds)
            best_margin = _margin(best_arch, best_detail, inc_wit_arch)

            def _try(prop: ArchitectureSpec) -> bool:
                nonlocal best_arch, best_arch_score, best_margin
                sc, det = self._explore_detail(prop, arch_seeds)
                mg = _margin(prop, det, inc_wit_arch)
                new_key, cur_key = _key(mg, sc), _key(best_margin, best_arch_score)
                if new_key[0] != cur_key[0]:
                    improved = new_key[0]
                else:
                    improved = new_key[1] > cur_key[1] + 0.001
                if improved:
                    best_arch, best_arch_score, best_margin = prop, sc, mg
                return improved

            tested_digests = {best_arch.digest()}

            def _try_unique(prop: ArchitectureSpec) -> bool:
                dg = prop.digest()
                if dg in tested_digests:
                    return False
                tested_digests.add(dg)
                return _try(prop)

            # Two-pass coordinate co-design over (eta, init_weights, explore_temperature)
            # to capture cross-curvature between step scale and prior initialization:
            for _ in range(2):
                for eta_b, eta_f in eta_choices:
                    op_var = BregmanOperatorSpec(
                        signal_op=chosen_spec.signal_op,
                        preconditioner_op=chosen_spec.preconditioner_op,
                        step_op=chosen_spec.step_op,
                        plasticity_op=chosen_spec.plasticity_op,
                        eta_base=eta_b,
                        eta_floor=min(eta_b, eta_f),
                    )
                    _try_unique(ArchitectureSpec(
                        init_weights=best_arch.init_weights,
                        operator=op_var,
                        explore_temperature=best_arch.explore_temperature,
                    ))
                for w_cand in prior_choices:
                    _try_unique(ArchitectureSpec(
                        init_weights=w_cand,
                        operator=best_arch.operator,
                        explore_temperature=best_arch.explore_temperature,
                    ))
                for t_cand in temp_choices:
                    _try_unique(ArchitectureSpec(
                        init_weights=best_arch.init_weights,
                        operator=best_arch.operator,
                        explore_temperature=t_cand,
                    ))
            chosen_spec = best_arch.operator
            explore_gain = best_arch_score - inc_arch_score
        else:
            explore_gain = best_score - inc_score

        cvar_eta, kl_pair = self._estimate_stage1_dual_witnesses(best_arch, incumbent)

        return Stage1DiscoveryReport(
            failure_signature=sig,
            witness_regime=witness_regime,
            selected_operator=chosen_spec,
            explore_minimax_gain=round(explore_gain, 6),
            shapley_attributions=shapley,
            coalition_count_evaluated=len(coalition_scores),
            selected_architecture=best_arch,
            cvar_dual_eta=cvar_eta,
            kl_dual_params=kl_pair,
            barrier_screen_margin=round(best_margin, 6),
        )

    def _barrier_screen(
        self,
        cand: ArchitectureSpec,
        inc_caps: Sequence[tuple[float, ...]],
        anchors: Sequence[TaskEpisode],
    ) -> float:
        """Theorem-E' certifiability margin of the paired barrier processes on exploration data.

        On the rescaled stream ``y = (b - L_j) / (2 - kappa_j)`` with null mean ``alpha_j`` and
        effect ``Delta_y = E[b_j] / (2 - kappa_j)``, the ONS bet is capped at
        ``lambda_max = f / alpha_j`` (``f`` = ``BettingEProcess`` max_bet_fraction). The best
        achievable log-wealth rate is (second order) the CAPPED Kelly rate
        ``g* = lam* Delta_y - lam*^2 (sigma_y^2 + Delta_y^2) / 2`` with
        ``lam* = min(lambda_max, Delta_y / (sigma_y^2 + Delta_y^2))``. When the cap binds,
        ``g* ~ lambda_max * Delta_y`` is LINEAR in the range-normalized effect, so low-variance
        margins are NOT certified at the SNR-based rate ``Delta^2 / (2 sigma^2)``.
        Predicted samples ``N_hat_j = SLACK * ln(1 / delta_{t,j}) / g*``. Returns
        ``min_j (1 - N_hat_j / N_max)``: positive iff every barrier is predicted certifiable;
        ``<= -1`` if some estimated margin is nonpositive.
        """
        floors = self.verifier.capability_floors
        kappas = self.verifier.barrier_kappas
        _, delta_bar, n_max = self.verifier.upcoming_budgets()
        log_thr = math.log(1.0 / delta_bar)
        # Matches V_0's barrier processes, which keep BettingEProcess's default 0.50
        # so every bet stays inside the exp-concave domain ONS needs.
        bet_frac = 0.50
        m = len(floors)
        n = len(anchors)
        sums = [0.0] * m
        sqs = [0.0] * m
        level_sums = [0.0] * m
        for ep, caps_old in zip(anchors, inc_caps):
            caps_new = evaluate_architecture_episode(cand, ep).capabilities
            for j in range(m):
                b = (caps_new[j] - floors[j]) - (1.0 - kappas[j]) * (caps_old[j] - floors[j])
                sums[j] += b
                sqs[j] += b * b
                level_sums[j] += caps_new[j]
        worst = math.inf
        for j in range(m):
            # V_0 also tests the candidate's own level against the floor; a candidate
            # below it cannot certify however large its contraction margin.
            floor_gap = level_sums[j] / n - floors[j]
            if floor_gap <= 0.0:
                worst = min(worst, -1.0 + floor_gap)
                continue
            mean = sums[j] / n
            var = max(1e-8, (sqs[j] / n - mean * mean) * n / max(1, n - 1))
            if mean <= 0.0:
                worst = min(worst, -1.0 + mean)
                continue
            c_min, kap = floors[j], kappas[j]
            span = 2.0 - kap
            alpha = (c_min + (1.0 - kap) * (1.0 - c_min)) / span
            lam_max = bet_frac / alpha
            d_y = mean / span
            s2_y = var / (span * span)
            lam = min(lam_max, d_y / (s2_y + d_y * d_y))
            growth = lam * d_y - 0.5 * lam * lam * (s2_y + d_y * d_y)
            n_hat = BARRIER_SCREEN_SLACK * log_thr / max(growth, 1e-9)
            worst = min(worst, 1.0 - n_hat / n_max)
        return worst

    def step_generation(
        self, *, mode: PromotionMode = "operator", ids_budget: int = 36
    ) -> tuple[Stage1DiscoveryReport, GenerationCertificate]:
        """Run one complete two-stage MFRI generation (Stage 1 explore -> Stage 2 V_0 confirm)."""
        inc = self.verifier.incumbent
        stage1 = self.select_candidate_stage1(inc, ids_budget=ids_budget, mode=mode)
        cand_arch = stage1.selected_architecture or ArchitectureSpec(
            init_weights=inc.init_weights,
            operator=stage1.selected_operator,
            explore_temperature=inc.explore_temperature,
        )
        req_samples: int | None = None
        if self.verifier.adaptive_horizon:
            # G_t-measurable confirmation sample allocation (Theorem G):
            # save confirmation compute when Stage-1 gain <= 0; allocate deeper horizon
            # for small positive Stage-2+ refinements above noise floor.
            delta_tr, _, hard_cap = self.verifier.upcoming_budgets()
            gain = stage1.explore_minimax_gain
            if gain <= 0.002 or cand_arch.digest() == inc.digest():
                req_samples = 24
            else:
                # Floor active proposals at verifier._max_samples so Theorem-E' linear-rate
                # barriers are never starved on large-gain t=1 jumps, while scaling up to
                # hard_cap for smaller Stage-2+ refinements:
                est_n = math.ceil(0.45 * math.log(1.0 / delta_tr) / max(gain * gain, 1e-5))
                req_samples = max(self.verifier._max_samples, min(hard_cap, est_n))

        cert = self.verifier.certify_and_maybe_promote(
            cand_arch,
            witness_regime=stage1.witness_regime,
            mode=mode,
            observed_explore_gain=stage1.explore_minimax_gain,
            cvar_dual_eta=stage1.cvar_dual_eta,
            kl_dual_params=stage1.kl_dual_params,
            requested_confirm_samples=req_samples,
        )
        return stage1, cert


# ── Wave 4: Drift-Aware SOCP Reference Weighting & WRAP DRO (arXiv:2610.07162) ──


@dataclass(frozen=True, slots=True)
class DriftAwareWeightCertificate:
    """Exact SOCP solution balancing temporal drift against effective sample size."""

    weights: tuple[float, ...]  # chronological w_1 .. w_N in Delta_N
    active_window: int          # K* active recent episodes
    effective_sample_size: float  # N_eff(w*) = 1 / ||w*||_2^2
    expected_lag: float         # D_1(w*) = sum_{i=1}^N w_i * (N + 1 - i)
    risk_radius: float          # rho * D_1(w*) + sigma_beta * ||w*||_2
    drift_rate: float
    beta: float


def compute_drift_aware_weights(
    n: int,
    drift_rate: float,
    *,
    beta: float = 0.05,
) -> DriftAwareWeightCertificate:
    """Solve the exact ``O(N)`` Second-Order Cone Program on ``Delta_N`` (Schneider & Kuhn 2026).

    Minimizes the next-period drift + concentration error bound from Theorem 2.3 of
    Schneider, Looser, Garin, Liu & Kuhn (https://arxiv.org/abs/2610.07162):

        ``min_{w in Delta_N} { drift_rate * sum_{i=1}^N w_i * (N + 1 - i)
                               + sqrt(ln(2 / beta) / 2) * ||w||_2 }``.

    By KKT stationarity on ``Delta_N``, every optimal vector takes the truncated
    affine-ramp form ``w_{N+1-ell} = max(0, theta - ell) / Z`` over ``ell in {1..K}``
    for some active support ``K in {1, ..., N}``, allowing exact closed-form global
    minimization without iterative solvers.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    rho = float(drift_rate)
    if not math.isfinite(rho) or rho < 0.0:
        raise ValueError("drift_rate must be finite and nonnegative")
    b_val = float(beta)
    if not (math.isfinite(b_val) and 0.0 < b_val < 1.0):
        raise ValueError("beta must lie within (0, 1)")

    sigma_b = math.sqrt(0.5 * math.log(2.0 / b_val))

    if n == 1:
        return DriftAwareWeightCertificate(
            weights=(1.0,),
            active_window=1,
            effective_sample_size=1.0,
            expected_lag=1.0,
            risk_radius=rho + sigma_b,
            drift_rate=rho,
            beta=b_val,
        )

    best_k = 1
    best_alpha = 0.0
    best_obj = rho + sigma_b

    for k in range(2, n + 1):
        ell_bar = 0.5 * (k + 1)
        s_k = (k * (k * k - 1)) / 12.0
        alpha_max = 2.0 / (k * (k - 1))
        if rho == 0.0:
            alpha_k = 0.0
        else:
            disc = (sigma_b * sigma_b) - (rho * rho) * s_k
            if disc <= 0.0:
                alpha_k = alpha_max
            else:
                alpha_int = rho / math.sqrt(k * disc)
                alpha_k = min(alpha_max, alpha_int)

        lag_k = ell_bar - alpha_k * s_k
        norm_sq_k = (1.0 / k) + (alpha_k * alpha_k) * s_k
        obj_k = rho * lag_k + sigma_b * math.sqrt(norm_sq_k)
        if obj_k < best_obj:
            best_obj = obj_k
            best_k = k
            best_alpha = alpha_k

    # Reconstruct chronological weights w_1 .. w_N (lag ell = N + 1 - i):
    if best_k == 1:
        chron = [0.0] * (n - 1) + [1.0]
    else:
        ell_bar = 0.5 * (best_k + 1)
        recent_desc = [
            max(0.0, (1.0 / best_k) - best_alpha * (ell - ell_bar))
            for ell in range(1, best_k + 1)
        ]
        s_w = math.fsum(recent_desc)
        recent_desc = [v / s_w for v in recent_desc]
        chron = [0.0] * (n - best_k) + list(reversed(recent_desc))

    norm_sq = math.fsum(w * w for w in chron)
    n_eff = 1.0 / max(1e-18, norm_sq)
    exp_lag = math.fsum(chron[i] * (n - i) for i in range(n))
    radius = rho * exp_lag + sigma_b * math.sqrt(norm_sq)
    return DriftAwareWeightCertificate(
        weights=tuple(chron),
        active_window=best_k,
        effective_sample_size=n_eff,
        expected_lag=exp_lag,
        risk_radius=radius,
        drift_rate=rho,
        beta=b_val,
    )


def estimate_episode_drift_rate(values: Sequence[float]) -> float:
    """Multi-scale split-window estimator of per-step mean drift ``varrho >= 0``."""
    m = len(values)
    if m < 6:
        return 0.0
    vals = [float(v) for v in values]
    overall_mu = math.fsum(vals) / m
    var_est = math.fsum((v - overall_mu) ** 2 for v in vals) / max(1, m - 1)

    best_rho = 0.0
    scales = {m // 2, max(3, m // 4), max(3, m // 6)}
    for w_len in scales:
        if w_len < 3 or m - w_len < 3:
            continue
        # 1. Global prefix vs recent tail:
        prefix = vals[:-w_len]
        tail = vals[-w_len:]
        mean_p = math.fsum(prefix) / len(prefix)
        mean_t = math.fsum(tail) / len(tail)
        se_pt = math.sqrt(var_est * (1.0 / len(prefix) + 1.0 / len(tail)))
        gap_pt = 0.5 * m
        rho_pt = max(0.0, abs(mean_t - mean_p) - 1.28 * se_pt) / max(1.0, gap_pt)
        if rho_pt > best_rho:
            best_rho = rho_pt

        # 2. Local adjacent windows vals[-2*w_len : -w_len] vs vals[-w_len:] (catches U-turns):
        if m >= 2 * w_len:
            prev_w = vals[-2 * w_len : -w_len]
            mean_prev = math.fsum(prev_w) / w_len
            se_loc = math.sqrt(var_est * (2.0 / w_len))
            rho_loc = max(0.0, abs(mean_t - mean_prev) - 1.28 * se_loc) / float(w_len)
            if rho_loc > best_rho:
                best_rho = rho_loc

    return best_rho


def evaluate_wrap_dro_bound(
    losses: Sequence[float],
    sensitivities: Sequence[float],
    weights: Sequence[float] | None = None,
    *,
    eps_transport: float = 0.0,
    tau_reweight: float = 0.0,
    phi_second_deriv: float = 1.0,
) -> dict[str, float]:
    """Compute the two-budget OT-phi DRO first-order upper objective (Theorem 3.6, arXiv:2610.07162).

    Decomposes distributional misspecification around weighted empirical law ``mu_w`` into:
        ``V_WRAP(eps, tau) = L_bar_w + Upsilon_w * eps + sqrt(2 / phi''(1)) * sigma_w * sqrt(tau)``,
    where ``sigma_w`` is the ``w``-weighted loss standard deviation (reweighting dispersion)
    and ``Upsilon_w`` is the ``w``-weighted dual-norm gradient sensitivity (transport cost).
    For KL divergence ``phi(t) = t ln t - t + 1``, ``phi''(1) == 1.0``.
    """
    n = len(losses)
    if n == 0 or len(sensitivities) != n:
        raise ValueError("losses and sensitivities must be non-empty with equal length")
    eps = float(eps_transport)
    tau = float(tau_reweight)
    phi_curv = float(phi_second_deriv)
    if eps < 0.0 or tau < 0.0 or phi_curv <= 0.0:
        raise ValueError("eps_transport, tau_reweight >= 0 and phi_second_deriv > 0 required")

    l_vec = [float(v) for v in losses]
    g_vec = [abs(float(g)) for g in sensitivities]
    if weights is None:
        w_vec = [1.0 / n] * n
    else:
        if len(weights) != n:
            raise ValueError("weights length must match losses")
        raw_w = [max(0.0, float(w)) for w in weights]
        s_w = math.fsum(raw_w)
        if s_w <= 0.0:
            raise ValueError("weights must have positive sum")
        w_vec = [w / s_w for w in raw_w]

    nominal = math.fsum(w_vec[i] * l_vec[i] for i in range(n))
    var_w = math.fsum(w_vec[i] * ((l_vec[i] - nominal) ** 2) for i in range(n))
    sigma_w = math.sqrt(max(0.0, var_w))
    upsilon_w = math.fsum(w_vec[i] * g_vec[i] for i in range(n))

    transport_term = upsilon_w * eps
    reweight_term = math.sqrt(2.0 / phi_curv) * sigma_w * math.sqrt(tau)
    return {
        "nominal_loss": nominal,
        "transport_penalty": transport_term,
        "reweight_penalty": reweight_term,
        "wrap_upper_loss": nominal + transport_term + reweight_term,
        "weighted_std": sigma_w,
        "weighted_sensitivity": upsilon_w,
    }


__all__ = [
    "AmbiguityMode",
    "ArchitectureSpec",
    "BASELINE_OPERATOR",
    "BregmanOperatorSpec",
    "DriftAwareWeightCertificate",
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
    "compute_drift_aware_weights",
    "cvar_dual_lower",
    "empirical_cvar_upper",
    "empirical_kl_dro_upper",
    "estimate_cvar_dual_eta",
    "estimate_episode_drift_rate",
    "estimate_kl_dual_params",
    "evaluate_architecture_episode",
    "evaluate_wrap_dro_bound",
    "kl_dro_fenchel_lower",
    "resolution_horizon",
    "stable_hash64",
    "verify_operator_totality",
]
