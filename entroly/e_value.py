"""Marginal null evidence from fixed scores, with dependence-safe averaging.

Conservative right-tail ranks include calibration ties. For exchangeable null
calibration/test scores from a fixed scorer, p is super-uniform. The fixed
power calibrator e(p)=0.5/sqrt(p) has integral one, so E[e] <= 1. Clipping it
down preserves this property: an upper bound on the mean survives any
pointwise decrease, which is why the clip is safe to apply unconditionally.
For the validity proof and the admissibility of this calibrator family, see
Vovk and Wang, Sections 2-4: https://arxiv.org/abs/1912.06116

The arithmetic mean of a fixed family of valid same-null e-values is valid
under arbitrary dependence. Their product is NOT valid from marginal
calibration alone; product/max/min diagnostics carry no rejection authority.
There is no optional-stopping, shift, selective-risk or answer-correctness
guarantee here. Failure to reject a null does not prove a claim is supported.
All statistical statements require genuine null data and a scorer/family
fixed independently of that data; this API cannot establish those assumptions.
"""

from __future__ import annotations

import bisect
import math
import random
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Sequence


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be finite numeric data")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} exceeds numeric range") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _alpha(value: float) -> float:
    value = _finite(value, "alpha")
    if not 0 < value < 1:
        raise ValueError("alpha must be within (0, 1)")
    return value


def _e_values(values: Sequence[float]) -> list[float]:
    checked = [_finite(value, "e-value") for value in values]
    if any(value < 0 for value in checked):
        raise ValueError("e-values must be nonnegative")
    return checked


# ── Empirical CDF helper ──────────────────────────────────────────────


class EmpiricalCDF:
    """Empirical CDF F̂(s) = (1/n) Σ I(x_i ≤ s).

    Returns 0.0 below all calibration points, 1.0 above all.
    """

    def __init__(self, calibration_scores: Sequence[float]):
        self._sorted = sorted(_finite(score, "calibration score") for score in calibration_scores)
        self._n = len(self._sorted)

    def __call__(self, s: float) -> float:
        s = _finite(s, "score")
        if self._n == 0:
            return 0.5
        # Number of calibration points <= s
        n_le = bisect.bisect_right(self._sorted, s)
        return n_le / self._n

    def conformal_p(self, s: float) -> float:
        """Right-tail conformal p-value: P(score >= s | H_0).

        p = (1 + number of calibration scores >= s) / (n+1).
        Ties are included, so a constant null has p=1, not 1/(n+1).
        """
        s = _finite(s, "score")
        if self._n == 0:
            return 1.0
        n_lt = bisect.bisect_left(self._sorted, s)
        # Conservative right-tail p (split-conformal):
        return (self._n - n_lt + 1) / (self._n + 1)

    def quantile(self, q: float) -> float:
        """Inverse CDF at level q ∈ [0,1]. Linear interpolation."""
        q = _finite(q, "quantile")
        if self._n == 0 or q <= 0:
            return 0.0
        if q >= 1:
            return 1.0
        idx = q * (self._n - 1)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return self._sorted[lo]
        frac = idx - lo
        return (1 - frac) * self._sorted[lo] + frac * self._sorted[hi]


# ── E-value calibrator ────────────────────────────────────────────────


@dataclass
class EValueCalibrator:
    """Maps a raw hallucination score to a calibrated e-value.

    e(s) = 0.5 / sqrt(p(s)). The integral of this decreasing p-to-e
    calibrator on (0,1) equals one; inverse-p alone is not an e-value.
    Empty calibration returns neutral evidence, e=1.
    """
    cdf: EmpiricalCDF
    max_evalue: float = 1e6
    eps: float = 1e-9

    def __post_init__(self) -> None:
        if not isinstance(self.cdf, EmpiricalCDF):
            raise ValueError("cdf must be an EmpiricalCDF")
        self.max_evalue = _finite(self.max_evalue, "max_evalue")
        self.eps = _finite(self.eps, "eps")
        if self.max_evalue <= 0 or not 0 < self.eps <= 1:
            raise ValueError("max_evalue must be positive and eps within (0,1]")

    @classmethod
    def fit(
        cls,
        calibration_scores: Sequence[float],
        *,
        max_evalue: float = 1e6,
    ) -> "EValueCalibrator":
        return cls(cdf=EmpiricalCDF(calibration_scores), max_evalue=max_evalue)

    def p_value(self, score: float) -> float:
        return self.cdf.conformal_p(score)

    def e_value(self, score: float) -> float:
        """A fixed valid p-to-e transform, clipped only downwards."""
        p = self.p_value(score)
        if not self.cdf._n:
            return min(self.max_evalue, 1.0)
        return min(self.max_evalue, 0.5 / math.sqrt(max(p, self.eps)))


# ── E-Product composition ─────────────────────────────────────────────


def e_product(e_values: Sequence[float]) -> float:
    """Multiplicative composition of e-values.

    Valid under independence or appropriate conditional e-value assumptions,
    which callers here do not establish. A diagnostic only for dependent layers.
    """
    values = _e_values(e_values)
    if any(e == 0 for e in values):
        return 0.0
    # Accumulate binary exponents separately: overflow followed by a small
    # factor must not become inf/NaN or destroy a representable final product.
    mantissa, exponent = 0.5, 1
    for e in values:
        part, shift = math.frexp(e)
        mantissa, adjustment = math.frexp(mantissa * part)
        exponent += shift + adjustment
    try:
        return math.ldexp(mantissa, exponent)
    except OverflowError:
        return sys.float_info.max  # diagnostic saturated at the finite limit


def e_mean(e_values: Sequence[float]) -> float:
    """Arithmetic mean of e-values — always a valid e-value, without
    requiring independence."""
    checked = _e_values(e_values)
    if not checked:
        return 1.0
    scale = max(checked)
    return scale * (math.fsum(e / scale for e in checked) / len(checked)) if scale else 0.0


def e_to_conservative_p(e: float) -> float:
    """Conservative p-value from an e-value: p = min(1, 1/e).

    Markov's inequality gives P(e >= t) ≤ E[e]/t ≤ 1/t under H_0, so
    p = 1/e is conservatively valid.
    """
    e = _e_values([e])[0]
    if e == 0:
        return 1.0
    return min(1.0, 1.0 / e)


# ── Worst-case bound across manifolds ─────────────────────────────────


@dataclass
class WorstCaseBound:
    """Legacy manifold report; only mean_e is dependence-safe null evidence.

    Max/product/min fields describe observed extremes, not worst-distribution
    guarantees. Valid marginal calibration on every fixed manifold is external.
    """
    worst_e: float
    joint_e: float
    mean_e: float
    worst_p: float
    per_manifold_e: dict[str, float] = field(default_factory=dict)
    per_manifold_p: dict[str, float] = field(default_factory=dict)
    evidence_method: str = "fixed-power-p-to-e-arithmetic-mean"
    e_product_scope: str = "diagnostic-only-independence-not-established"
    statistical_scope: str = "single-null-test-under-exchangeability-not-answer-correctness"
    production_authority: bool = False

    @property
    def reject_at_alpha(self) -> bool:
        """Compatibility property: reject the common null at default alpha=.05."""
        return self.reject()

    def reject(self, alpha: float = 0.05) -> bool:
        """Test the common null using the mean, not a dependent product."""
        return e_to_conservative_p(self.mean_e) <= _alpha(alpha)

    def as_dict(self) -> dict:
        return {
            "worst_e": self.worst_e,
            "joint_e": self.joint_e,
            "mean_e": self.mean_e,
            "worst_p": self.worst_p,
            "per_manifold_e": self.per_manifold_e,
            "per_manifold_p": self.per_manifold_p,
            "evidence_method": "fixed-power-p-to-e-arithmetic-mean",
            "e_product_scope": "diagnostic-only-independence-not-established",
            "statistical_scope": "single-null-test-under-exchangeability-not-answer-correctness",
            "production_authority": False,
        }


def manifold_conditional_crc(
    test_scores: dict[str, float],
    calibrators: dict[str, EValueCalibrator],
) -> WorstCaseBound:
    """Report fixed-manifold rank diagnostics and dependence-safe mean evidence.

    The legacy name does not imply selective-risk control or shift robustness.

    Args:
        test_scores: dict {manifold_name -> score}
        calibrators: dict {manifold_name -> EValueCalibrator}
    """
    per_e: dict[str, float] = {}
    per_p: dict[str, float] = {}
    for name, score in test_scores.items():
        score = _finite(score, "score")
        cal = calibrators.get(name)
        if cal is None:
            # Unknown manifold: be conservative (e=1, p=1)
            per_e[name] = 1.0
            per_p[name] = 1.0
            continue
        per_e[name] = cal.e_value(score)
        per_p[name] = cal.p_value(score)

    if not per_e:
        return WorstCaseBound(worst_e=1.0, joint_e=1.0, mean_e=1.0, worst_p=1.0)

    worst_e = max(per_e.values())
    joint_e = e_product(list(per_e.values()))
    mean_e_ = e_mean(list(per_e.values()))
    worst_p = min(per_p.values())

    return WorstCaseBound(
        worst_e=worst_e,
        joint_e=joint_e,
        mean_e=mean_e_,
        worst_p=worst_p,
        per_manifold_e=per_e,
        per_manifold_p=per_p,
    )


# ── Multi-layer e-value composition ──────────────────────────────────


@dataclass
class LayerEvidence:
    """E-value evidence from one of the EICV 6 layers.

    Each layer produces a hallucination score in [0,1]. The score is
    converted to an e-value using a layer-specific calibrator (fit on
    a held-out grounded set).
    """
    name: str               # e.g. "esg", "rnr", "gamma", "nli_bidir", "sem_entropy"
    score: float            # raw layer score in [0,1] (higher = more hallucinated)
    e_value: float          # calibrated e-value
    p_value: float          # conformal p-value


@dataclass
class CompositeCertificate:
    """Legacy report of null evidence; not a semantic correctness certificate.

    The fixed mean can reject the calibrated common null. Failure to reject
    abstains, because a low e-value cannot establish a claim's correctness.
    """
    layers: list[LayerEvidence]
    e_product: float
    e_mean: float
    decision: str        # "supported" | "hallucinated" | "abstain"
    alpha: float = 0.05
    worst_case: WorstCaseBound | None = None
    evidence_method: str = "fixed-power-p-to-e-arithmetic-mean"
    e_product_scope: str = "diagnostic-only-independence-not-established"
    statistical_scope: str = "single-null-test-under-exchangeability-not-answer-correctness"
    production_authority: bool = False

    def as_dict(self) -> dict:
        return {
            "layers": [layer.__dict__ for layer in self.layers],
            "e_product": self.e_product,
            "e_mean": self.e_mean,
            "decision": self.decision,
            "alpha": self.alpha,
            "worst_case": self.worst_case.as_dict() if self.worst_case else None,
            "evidence_method": "fixed-power-p-to-e-arithmetic-mean",
            "e_product_scope": "diagnostic-only-independence-not-established",
            "statistical_scope": "single-null-test-under-exchangeability-not-answer-correctness",
            "production_authority": False,
        }


def build_certificate(
    layer_scores: dict[str, float],
    calibrators: dict[str, EValueCalibrator],
    *,
    alpha: float = 0.05,
    abstain_band: tuple[float, float] = (0.3, 3.0),
    worst_case: WorstCaseBound | None = None,
) -> CompositeCertificate:
    """Assess the common calibrated null using a dependence-safe mean.

    Args:
        layer_scores: dict {layer_name -> score ∈ [0,1]}.
        calibrators: dict {layer_name -> EValueCalibrator} fit on grounded set.
        alpha: significance level (default 0.05 → e-threshold 20).
        abstain_band: validated legacy argument; low evidence now abstains.
        worst_case: optional manifold-conditional CRC result.

    Returns:
        CompositeCertificate with layer breakdown + decision.
    """
    alpha = _alpha(alpha)
    if not isinstance(abstain_band, (tuple, list)) or len(abstain_band) != 2:
        raise ValueError("abstain_band must contain two ordered nonnegative values")
    low, high = _e_values(abstain_band)
    if low > high:
        raise ValueError("abstain_band must be ordered")
    layers: list[LayerEvidence] = []
    e_vals: list[float] = []
    for name, score in layer_scores.items():
        score = _finite(score, "score")
        cal = calibrators.get(name)
        if cal is None:
            e, p = 1.0, 1.0
        else:
            e = cal.e_value(score)
            p = cal.p_value(score)
        layers.append(LayerEvidence(
            name=name,
            score=score,
            e_value=e,
            p_value=p,
        ))
        e_vals.append(e)

    ep = e_product(e_vals)
    em = e_mean(e_vals)

    # Do not infer support from failure to reject a null hypothesis.
    decision = "hallucinated" if e_to_conservative_p(em) <= alpha else "abstain"

    return CompositeCertificate(
        layers=layers,
        e_product=ep,
        e_mean=em,
        decision=decision,
        alpha=alpha,
        worst_case=worst_case,
    )


# ── Anytime-valid ONS betting e-process (Ville's inequality) ──────────

_ONS_STEP_SCALE = 2.0 / (2.0 - math.log(3.0))


@dataclass(slots=True)
class BettingStepRecord:
    """Audit record for one sequential observation in ``BettingEProcess``."""

    step: int
    loss: float
    bet_lambda: float
    multiplier: float
    wealth: float
    max_wealth: float
    anytime_p: float
    rejected: bool


class BettingEProcess:
    """Online-Newton-Step predictable-betting test supermartingale (Ville's inequality).

    Tests the sequential conditional-mean null hypothesis
        ``H_0: E[loss_t | F_{t-1}] <= null_risk`` for all ``t >= 1``,
    where each observed loss lies in ``[0, 1]``.

    Construction (Waudby-Smith & Ramdas, https://arxiv.org/abs/2010.09686;
    anytime-valid conformal risk control, https://arxiv.org/abs/2602.04364,
    https://arxiv.org/abs/2606.29054):
    - Start with ``M_0 = 1``, ``A_0 = 1``, and predictable bet ``lambda_1 = 0``.
    - At step ``t``, observe ``loss_t in [0, 1]`` and update wealth using the
      pre-observation bet ``lambda_t in [0, 1 / (2 * null_risk)]``:
          ``m_t = 1 + lambda_t * (loss_t - null_risk) >= 0.5 > 0``
          ``M_t = min(1e300, M_{t-1} * m_t)``
    - Update the Online Newton Step (ONS) predictable bet for step ``t + 1``
      using ``z_t = (loss_t - null_risk) / m_t`` and ``A_t = A_{t-1} + z_t^2``:
          ``lambda_{t+1} = clip(lambda_t + (2 / (2 - ln 3)) * z_t / A_t, 0, 1 / (2 * null_risk))``

    Why this holds under optional stopping:
    - Because ``lambda_t >= 0`` is ``F_{t-1}``-measurable and ``m_t >= 0.5``,
      ``E[m_t | F_{t-1}] <= 1`` under ``H_0``; upper-clipping at ``1e300`` is
      concave and nondecreasing, so Jensen's inequality preserves the
      nonnegative supermartingale property ``E[M_t | F_{t-1}] <= M_{t-1}``.
    - By Ville's inequality, for any data-dependent stopping time ``tau``:
          ``P_{H_0}(exists t >= 1 : M_t >= 1 / delta) <= delta``.
    - On ``[-0.5, inf)``, ``x -> ln(1 + x)`` is exp-concave, giving ONS
      ``O(ln T)`` log-wealth regret relative to the best fixed Kelly fraction in
      ``[0, 1 / (2 * null_risk)]``.

    Scope: valid for sequential optional stopping on bounded ``[0, 1]`` losses
    under the stated conditional-mean null. Does not establish distribution
    stationarity or model answer correctness on its own.
    """

    def __init__(
        self,
        *,
        null_risk: float = 0.10,
        delta: float = 0.05,
        max_bet_fraction: float = 0.50,
    ) -> None:
        self.null_risk = _alpha(null_risk)
        self.delta = _alpha(delta)
        frac = _finite(max_bet_fraction, "max_bet_fraction")
        if not 0.0 < frac < 1.0:
            raise ValueError("max_bet_fraction must be within (0, 1)")
        # Default 0.50 keeps lambda_t * (loss_t - null_risk) >= -0.5, inside the
        # exp-concave domain of ln(1 + x) required by ONS.
        self.max_bet = frac / self.null_risk
        self.threshold = 1.0 / self.delta

        self._wealth: float = 1.0
        self._max_wealth: float = 1.0
        self._bet: float = 0.0
        self._grad_sq_sum: float = 1.0
        self._steps: int = 0
        self._loss_sum: float = 0.0
        self._history: list[BettingStepRecord] = []

    def next_bet(self) -> float:
        """Predictable betting fraction ``lambda_{t+1}`` measurable w.r.t. history ``<= t``."""
        return self._bet

    def update(self, loss: float) -> BettingStepRecord:
        """Ingest one bounded loss in ``[0, 1]`` and advance the ONS test supermartingale."""
        val = _finite(loss, "loss")
        if not 0.0 <= val <= 1.0:
            raise ValueError("loss must be within [0, 1]")

        lam = self._bet
        excess = val - self.null_risk
        multiplier = 1.0 + lam * excess
        self._wealth = min(1e300, self._wealth * multiplier)
        if self._wealth > self._max_wealth:
            self._max_wealth = self._wealth

        # ONS update for step t + 1 (strictly after evaluating wealth at step t).
        z_t = excess / multiplier
        self._grad_sq_sum += z_t * z_t
        cand = lam + _ONS_STEP_SCALE * (z_t / self._grad_sq_sum)
        self._bet = max(0.0, min(self.max_bet, cand))

        self._steps += 1
        self._loss_sum += val

        rec = BettingStepRecord(
            step=self._steps,
            loss=val,
            bet_lambda=lam,
            multiplier=multiplier,
            wealth=self._wealth,
            max_wealth=self._max_wealth,
            anytime_p=min(1.0, 1.0 / max(self._max_wealth, 1.0)),
            rejected=self._max_wealth >= self.threshold,
        )
        self._history.append(rec)
        return rec

    @property
    def wealth(self) -> float:
        return self._wealth

    @property
    def max_wealth(self) -> float:
        return self._max_wealth

    @property
    def anytime_p(self) -> float:
        return min(1.0, 1.0 / max(self._max_wealth, 1.0))

    @property
    def rejected(self) -> bool:
        return self._max_wealth >= self.threshold

    @property
    def steps(self) -> int:
        return self._steps

    def summary(self) -> dict[str, object]:
        mean_loss = self._loss_sum / self._steps if self._steps else 0.0
        return {
            "steps": self._steps,
            "null_risk": self.null_risk,
            "delta": self.delta,
            "threshold": self.threshold,
            "wealth": self._wealth,
            "max_wealth": self._max_wealth,
            "anytime_p": self.anytime_p,
            "rejected": self.rejected,
            "empirical_loss_mean": round(mean_loss, 6),
            "next_bet": round(self._bet, 6),
            "method": "ons-predictable-betting-supermartingale-ville",
        }


# ── Reference-null calibrated e-process boundaries & conformal e-detectors ──


def _conformal_rank_index(alpha: float, num_ref: int) -> int:
    """Exact rational ``ceil((1 - alpha) * (B + 1))`` immune to IEEE-754 float drift."""
    alpha_checked = _alpha(alpha)
    if isinstance(num_ref, bool) or not isinstance(num_ref, int) or num_ref < 1:
        raise ValueError("num_ref must be a positive integer")
    try:
        alpha_q = Fraction(str(alpha_checked))
    except ValueError:
        alpha_q = Fraction.from_float(alpha_checked)
    prod = (Fraction(1, 1) - alpha_q) * (num_ref + 1)
    # Exact ceiling of rational p / q with q > 0: -(-p // q)
    return int(-(-prod.numerator // prod.denominator))


class ReferenceNullCalibrator:
    """Finite-horizon reference-null threshold calibrator for e-processes.

    Implements Theorem 2.1 and Theorem 2.2 of Ding, Wei, Zhu & Dai (2026,
    https://arxiv.org/abs/2609.32678):

    Given a finite horizon ``T >= 1``, a deterministic positive template
    ``g = (g_0, g_1, ..., g_T)`` (default flat ``g_t == 1``), and ``B >= 1``
    reference-null normalized path maxima
        ``R_{g,b} = max_{0 <= t <= T} (M_t^{(b)} / g_t)``,
    sort ``R_{g,(1)} <= ... <= R_{g,(B)}`` with ``R_{g,(B+1)} := +inf`` and set
        ``k_{alpha, B} = ceil((1 - alpha) * (B + 1))``,
        ``q_hat_alpha(g) = R_{g,(k_{alpha, B})}``.

    Stopping at ``nu_alpha = inf{0 <= t <= T : M_t > q_hat_alpha(g) * g_t}``
    (strict inequality ``>``) satisfies finite-sample Type-I error control
    ``P_0(nu_alpha <= T) <= alpha`` whenever the test trajectory and the ``B``
    reference trajectories are exchangeable under ``P_0``.

    Note on union-bound hygiene: when ``k_{alpha, B} <= B``, ``q_hat_alpha(g)``
    is used directly without taking ``min(q_hat_alpha, 1 / alpha)``; combining
    both rules post-hoc would test a union of two events with bound ``2 * alpha``.
    Only when ``k_{alpha, B} > B`` (deterministic underfunded ``B < 1/alpha - 1``)
    and ``g_t == 1`` does ``rejects_at`` fall back deterministically to Ville's
    ``M_t >= 1 / alpha``.
    """

    def __init__(
        self,
        reference_maxima: Sequence[float],
        *,
        horizon: int,
        template: Sequence[float] | None = None,
    ) -> None:
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        checked_max = _e_values(reference_maxima)
        if not checked_max:
            raise ValueError("reference_maxima must contain at least one value")

        if template is None:
            tpl = tuple(1.0 for _ in range(horizon + 1))
            is_flat_unit = True
        else:
            if len(template) != horizon + 1:
                raise ValueError("template must have length horizon + 1 (indices 0..T)")
            tpl_list = [_finite(v, "template value") for v in template]
            if any(v <= 0.0 for v in tpl_list):
                raise ValueError("template values must be strictly positive")
            tpl = tuple(tpl_list)
            is_flat_unit = all(v == 1.0 for v in tpl)

        self.horizon = horizon
        self.template = tpl
        self._is_flat_unit = is_flat_unit
        self._sorted = sorted(checked_max)
        self.num_trajectories = len(self._sorted)

    @classmethod
    def from_trajectories(
        cls,
        trajectories: Sequence[Sequence[float]],
        *,
        template: Sequence[float] | None = None,
        includes_t0: bool = False,
    ) -> "ReferenceNullCalibrator":
        """Build calibrator from ``B`` reference e-process paths over ``T`` steps."""
        if not trajectories:
            raise ValueError("trajectories must be non-empty")
        raw_len = len(trajectories[0])
        if raw_len == 0 or (includes_t0 and raw_len < 2):
            raise ValueError("each trajectory must include at least step 1")
        horizon = raw_len - 1 if includes_t0 else raw_len

        if template is None:
            tpl = tuple(1.0 for _ in range(horizon + 1))
        else:
            if len(template) != horizon + 1:
                raise ValueError("template must have length horizon + 1")
            tpl = tuple(_finite(v, "template value") for v in template)
            if any(v <= 0.0 for v in tpl):
                raise ValueError("template values must be strictly positive")

        maxima: list[float] = []
        for path in trajectories:
            if len(path) != raw_len:
                raise ValueError("all reference trajectories must share the same horizon")
            vals = _e_values(path)
            full_vals = vals if includes_t0 else [1.0, *vals]
            r_b = max(m_t / g_t for m_t, g_t in zip(full_vals, tpl))
            maxima.append(r_b)
        return cls(maxima, horizon=horizon, template=tpl)

    def threshold(self, alpha: float = 0.05) -> float:
        """Return ``q_hat_alpha(g)`` (or ``+inf`` if ``B + 1 < 1 / alpha``)."""
        k = _conformal_rank_index(alpha, self.num_trajectories)
        if k > self.num_trajectories:
            return math.inf
        return self._sorted[k - 1]

    def boundary_at(self, step: int, alpha: float = 0.05) -> float:
        """Return ``q_hat_alpha(g) * g_step`` for ``0 <= step <= T`` (``+inf`` beyond ``T``)."""
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a nonnegative integer")
        alpha_checked = _alpha(alpha)
        if step > self.horizon:
            return math.inf
        q = self.threshold(alpha_checked)
        if math.isinf(q):
            return math.inf
        return q * self.template[step]

    def rejects_at(self, step: int, wealth: float, alpha: float = 0.05) -> bool:
        """Evaluate finite-sample calibrated stopping rule at ``(step, wealth)``."""
        w = _e_values([wealth])[0]
        alpha_checked = _alpha(alpha)
        k = _conformal_rank_index(alpha_checked, self.num_trajectories)
        if k > self.num_trajectories:
            # Deterministic fallback when B is too small to resolve alpha:
            if self._is_flat_unit:
                return w >= (1.0 / alpha_checked)
            return False
        if step < 0 or step > self.horizon:
            return False
        return w > (self._sorted[k - 1] * self.template[step])

    def sequential_p_value(self, observed_normalized_max: float) -> float:
        """Conformalized sequential p-value ``(1 + #{b : R_{g,b} >= x}) / (B + 1)``."""
        x = _e_values([observed_normalized_max])[0]
        n_lt = bisect.bisect_left(self._sorted, x)
        n_ge = self.num_trajectories - n_lt
        return (1 + n_ge) / (self.num_trajectories + 1)


@dataclass(slots=True)
class _KTRestartOrigin:
    """State of a single Krichevsky-Trofimov histogram conformal martingale started after ``origin``."""

    origin: int
    prior_weight: float
    wealth: float
    age: int
    bin_counts: list[int]


@dataclass(slots=True)
class ConformalDetectorStep:
    """Audit record for one observation in ``RestartedConformalChangeDetector``."""

    step: int
    score: float
    conformal_p: float
    base_martingale: float
    restart_e_value: float
    max_restart_e_value: float
    sr_detector: float
    cusum_detector: float
    estimated_changepoint: int
    pfa_rejected: bool
    arl_detected: bool


def _restart_prior_weight(origin: int) -> float:
    """Telescoping heavy-tailed prior ``pi_0 = 1/2``, ``pi_s = 1 / (2 * s * (s + 1))`` for ``s >= 1``.

    Exact partial sum for ``t >= 1``:
        ``sum_{s=0}^{t-1} pi_s = 1 - 1 / (2 * t)``,
    leaving exact unopened capital reserve ``1 / (2 * t)`` with ``pi_s ~ 1 / (2 * s^2)``.
    """
    if origin == 0:
        return 0.5
    return 0.5 / (origin * (origin + 1))


def _nonincreasing_pava_multiplier(
    counts: list[int], denom: float, j_bins: int, target_bin: int
) -> float:
    """Return ``J * q_tilde[target_bin]`` for the isotonic non-increasing projection
    ``q_tilde_0 >= q_tilde_1 >= ... >= q_tilde_{J-1}`` of KT bin probabilities.

    Preserves ``sum_{j=0}^{J-1} q_tilde_j == 1`` identically via Pool-Adjacent-Violators,
    keeping ``E_0[f_t | G_{t-1}] == 1`` while ensuring recovery observations (``p_t`` near 1)
    pool to neutral ``1.0`` rather than triggering one-sided degradation alarms.
    """
    b_sum: list[float] = []
    b_len: list[int] = []
    for c in counts:
        s_val = c + 0.5
        w_val = 1
        while b_sum and (b_sum[-1] * w_val < s_val * b_len[-1]):
            s_val += b_sum.pop()
            w_val += b_len.pop()
        b_sum.append(s_val)
        b_len.append(w_val)

    idx = 0
    for s_val, w_val in zip(b_sum, b_len):
        if idx + w_val > target_bin:
            return j_bins * (s_val / (w_val * denom))
        idx += w_val
    return 1.0


class RestartedConformalChangeDetector:
    """Distribution-free sequential change-point & exchangeability monitor.

    Combines two complementary September 2026 martingale constructions over
    smoothed conformal p-values ``p_t in [0, 1]``:

    1. **Adaptive Krichevsky-Trofimov (KT) Histogram Restart Mixture E-Process**
       (Ding, Wei, Zhu & Dai, https://arxiv.org/abs/2609.32678, Section 3.1-3.3):
       - Under any exchangeable pre-change law ``P_0`` on ``(X_1, ..., X_T)``
         with independent ``U_t ~ Unif(0, 1)`` tie-breaking, smoothed conformal
         p-values ``p_1, ..., p_T`` are mutually independent ``Unif(0, 1)``.
       - Partitioning ``[0, 1]`` into ``J >= 2`` equal bins, origin ``s`` uses
         the predictable KT predictive density
             ``f_t^{(s, J)}(p_t) = J * (N_{bin(p_t)}^{(s)}(t - 1) + 0.5) / ((t - 1 - s) + 0.5 * J)``,
         whose integral on ``[0, 1]`` equals ``1`` identically at every step.
       - Weighting origins by ``pi_0 = 1/2``, ``pi_s = 1 / (2 * s * (s + 1))``
         with unopened reserve ``1 / (2 * t)`` yields an exact nonnegative
         ``(G_t)``-martingale ``M_t^{R, J}`` starting at ``1``, controlling
         Probability of False Alarm (PFA) under ``P_0`` via either a pivotal
         ``ReferenceNullCalibrator`` (``P_0(nu_alpha <= T) <= alpha``) or
         Ville's anytime threshold ``1 / alpha``.

    2. **Shiryaev-Roberts (SR) & CUSUM Conformal E-Detectors**
       (Bhattacharyya & Ramdas, https://arxiv.org/abs/2609.27179, Section 2.3):
       - ``D_t^{SR} = sum_{s=0}^{t-1} M_t^{(s, J)}`` and ``D_t^{CUSUM} = max_{0 <= s < t} M_t^{(s, J)}``
         make ``D_t^{SR} - t`` a zero-mean ``(G_t)``-martingale under ``P_0``.
       - Stopping at ``tau_{SR}(gamma) = inf{t >= 1 : D_t^{SR} >= gamma}`` controls
         null Average Run Length ``E_0[tau_{SR}(gamma)] >= gamma`` AND windowed
         false-alarm probability ``P_0(tau_{SR}(gamma) <= m) <= m / gamma``, while
         eliminating the ``Omega(T)`` pre-change dilution of un-restarted conformal
         martingales on late regime shifts.

    Bounded-memory exactness: when active origins exceed ``max_active_origins``,
    the oldest non-leading origin ``s >= 1`` stops betting (setting future
    predictable density ``f_u^{(s)} == 1`` for ``u > t``) and folds into scalar
    accumulators, preserving exact martingale and e-detector identities in ``O(1)``
    per-step memory.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        arl_threshold: float = 100.0,
        num_bins: int = 4,
        direction: str = "upper",
        max_active_origins: int = 512,
        calibrator: ReferenceNullCalibrator | None = None,
        seed: int | None = 20260901,
    ) -> None:
        self.alpha = _alpha(alpha)
        arl = _finite(arl_threshold, "arl_threshold")
        if arl <= 1.0:
            raise ValueError("arl_threshold must exceed 1.0")
        if isinstance(num_bins, bool) or not isinstance(num_bins, int) or num_bins < 2:
            raise ValueError("num_bins must be an integer >= 2")
        if direction not in ("upper", "lower", "both"):
            raise ValueError("direction must be 'upper', 'lower', or 'both'")
        if (
            isinstance(max_active_origins, bool)
            or not isinstance(max_active_origins, int)
            or max_active_origins < 4
        ):
            raise ValueError("max_active_origins must be an integer >= 4")

        self.arl_threshold = arl
        self.num_bins = num_bins
        self.direction = direction
        self.max_active_origins = max_active_origins
        self.calibrator = calibrator
        self._seed = seed
        self._rng = random.Random(seed)

        self._sorted_scores: list[float] = []
        self._active: list[_KTRestartOrigin] = []
        self._frozen_mixture_sum: float = 0.0
        self._frozen_sr_sum: float = 0.0
        self._frozen_cusum_max: float = 0.0
        self._frozen_cusum_origin: int = 0
        self._steps: int = 0
        self._max_restart_e: float = 1.0
        self._pfa_rejected: bool = False
        self._arl_detected: bool = False
        self._last_step: ConformalDetectorStep | None = None

    def reset(self) -> None:
        """Reset sequential state (e.g. after adapting to a confirmed regime shift)."""
        self._sorted_scores.clear()
        self._active.clear()
        self._frozen_mixture_sum = 0.0
        self._frozen_sr_sum = 0.0
        self._frozen_cusum_max = 0.0
        self._frozen_cusum_origin = 0
        self._steps = 0
        self._max_restart_e = 1.0
        self._pfa_rejected = False
        self._arl_detected = False
        self._last_step = None

    def update(self, score: float, *, u_tie: float | None = None) -> ConformalDetectorStep:
        """Ingest scalar observation ``X_t`` and advance conformal e-process & e-detectors."""
        raw_score = _finite(score, "score")
        oriented = -raw_score if self.direction == "lower" else raw_score

        if u_tie is None:
            u = self._rng.random()
        else:
            u = _finite(u_tie, "u_tie")
            if not 0.0 <= u <= 1.0:
                raise ValueError("u_tie must lie within [0, 1]")

        bisect.insort(self._sorted_scores, oriented)
        t = len(self._sorted_scores)
        lo = bisect.bisect_left(self._sorted_scores, oriented)
        hi = bisect.bisect_right(self._sorted_scores, oriented)
        n_eq = hi - lo
        n_gt = t - hi
        p_t = max(0.0, min(1.0, (n_gt + u * n_eq) / t))
        return self._advance_with_p(raw_score, p_t)

    def update_p_value(self, p_value: float) -> ConformalDetectorStep:
        """Advance directly from a pivotal ``p_t in [0, 1]`` observation."""
        p_t = _finite(p_value, "p_value")
        if not 0.0 <= p_t <= 1.0:
            raise ValueError("p_value must lie within [0, 1]")
        return self._advance_with_p(p_t, p_t)

    def _advance_with_p(self, raw_score: float, p_t: float) -> ConformalDetectorStep:
        self._steps += 1
        t = self._steps
        j_bins = self.num_bins
        half_j = 0.5 * j_bins
        b_idx = min(j_bins - 1, max(0, int(p_t * j_bins)))

        # 1. Update existing origins s in {0, ..., t - 2} using predictable counts from <= t - 1:
        active_mix = 0.0
        active_sr = 0.0
        best_w = self._frozen_cusum_max
        best_origin = self._frozen_cusum_origin
        monotone = self.direction != "both"

        for comp in self._active:
            denom = comp.age + half_j
            if monotone:
                mult = _nonincreasing_pava_multiplier(
                    comp.bin_counts, denom, j_bins, b_idx
                )
            else:
                mult = j_bins * ((comp.bin_counts[b_idx] + 0.5) / denom)
            w_new = min(1e300, comp.wealth * mult)
            comp.wealth = w_new
            comp.bin_counts[b_idx] += 1
            comp.age += 1
            active_mix += comp.prior_weight * w_new
            active_sr += w_new
            if w_new >= best_w:
                best_w = w_new
                best_origin = comp.origin

        # 2. Spawn origin s = t - 1 (at step t, age=0 prior to p_t => predictable mult == 1.0):
        origin_s = t - 1
        pi_s = _restart_prior_weight(origin_s)
        init_counts = [0] * j_bins
        init_counts[b_idx] = 1
        new_comp = _KTRestartOrigin(
            origin=origin_s,
            prior_weight=pi_s,
            wealth=1.0,
            age=1,
            bin_counts=init_counts,
        )
        self._active.append(new_comp)
        active_mix += pi_s  # pi_s * 1.0
        active_sr += 1.0
        if 1.0 > best_w or t == 1:
            best_w = max(best_w, 1.0)
            if best_w == 1.0:
                best_origin = origin_s

        # 3. Exact reserve 1 - sum_{s=0}^{t-1} pi_s = 1 / (2 * t):
        reserve = 0.5 / t
        restart_e = min(1e300, self._frozen_mixture_sum + active_mix + reserve)
        if restart_e > self._max_restart_e:
            self._max_restart_e = restart_e

        sr_val = min(1e300, self._frozen_sr_sum + active_sr)
        cusum_val = best_w
        base_m = self._active[0].wealth  # origin 0 is never folded

        # 4. Evaluate PFA and ARL stopping rules:
        if self.calibrator is not None:
            step_pfa = self.calibrator.rejects_at(t, restart_e, self.alpha)
        else:
            step_pfa = restart_e >= (1.0 / self.alpha)
        if step_pfa:
            self._pfa_rejected = True
        if sr_val >= self.arl_threshold:
            self._arl_detected = True

        # 5. Bounded-memory stopped-martingale folding (strictly G_t-measurable for step t + 1):
        if len(self._active) > self.max_active_origins:
            # Keep index 0 (base martingale) and current CUSUM leader; fold oldest remaining origin:
            fold_idx = 1
            if self._active[fold_idx].origin == best_origin and len(self._active) > 2:
                fold_idx = 2
            folded = self._active.pop(fold_idx)
            self._frozen_mixture_sum += folded.prior_weight * folded.wealth
            self._frozen_sr_sum += folded.wealth
            if folded.wealth > self._frozen_cusum_max:
                self._frozen_cusum_max = folded.wealth
                self._frozen_cusum_origin = folded.origin

        rec = ConformalDetectorStep(
            step=t,
            score=raw_score,
            conformal_p=p_t,
            base_martingale=base_m,
            restart_e_value=restart_e,
            max_restart_e_value=self._max_restart_e,
            sr_detector=sr_val,
            cusum_detector=cusum_val,
            estimated_changepoint=best_origin,
            pfa_rejected=self._pfa_rejected,
            arl_detected=self._arl_detected,
        )
        self._last_step = rec
        return rec

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def pfa_rejected(self) -> bool:
        return self._pfa_rejected

    @property
    def arl_detected(self) -> bool:
        return self._arl_detected

    @property
    def max_restart_e_value(self) -> float:
        return self._max_restart_e

    def summary(self) -> dict[str, object]:
        last = self._last_step
        return {
            "steps": self._steps,
            "alpha": self.alpha,
            "arl_threshold": self.arl_threshold,
            "num_bins": self.num_bins,
            "direction": self.direction,
            "calibrated_threshold": (
                self.calibrator.threshold(self.alpha) if self.calibrator is not None else 1.0 / self.alpha
            ),
            "base_martingale": last.base_martingale if last is not None else 1.0,
            "restart_e_value": last.restart_e_value if last is not None else 1.0,
            "max_restart_e_value": self._max_restart_e,
            "sr_detector": last.sr_detector if last is not None else 0.0,
            "cusum_detector": last.cusum_detector if last is not None else 0.0,
            "estimated_changepoint": last.estimated_changepoint if last is not None else 0,
            "pfa_rejected": self._pfa_rejected,
            "arl_detected": self._arl_detected,
            "method": "restarted-kt-conformal-martingale-and-sr-e-detector",
        }


def calibrate_pivotal_conformal_threshold(
    *,
    horizon: int,
    alpha: float = 0.05,
    num_trajectories: int = 199,
    num_bins: int = 4,
    direction: str = "upper",
    use_restart_mixture: bool = True,
    max_active_origins: int = 512,
    template: Sequence[float] | None = None,
    seed: int = 20260932,
) -> ReferenceNullCalibrator:
    """Calibrate a distribution-free reference-null boundary for KT conformal martingales.

    Because smoothed conformal p-values under any exchangeable law ``P_0`` are
    exact i.i.d. ``Unif(0, 1)`` pivots, ``B = num_trajectories`` independent
    trajectories simulated from ``Unif(0, 1)^horizon`` are exchangeable with
    the live test trajectory under every ``P_0`` (Ding et al. 2026, Theorem 2.2
    & Section 3.1).
    """
    _alpha(alpha)
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if (
        isinstance(num_trajectories, bool)
        or not isinstance(num_trajectories, int)
        or num_trajectories < 1
    ):
        raise ValueError("num_trajectories must be a positive integer")

    rng = random.Random(seed)
    paths: list[list[float]] = []
    for _ in range(num_trajectories):
        det = RestartedConformalChangeDetector(
            alpha=alpha,
            num_bins=num_bins,
            direction=direction,
            max_active_origins=max_active_origins,
        )
        traj: list[float] = []
        for _ in range(horizon):
            rec = det.update_p_value(rng.random())
            traj.append(rec.restart_e_value if use_restart_mixture else rec.base_martingale)
        paths.append(traj)

    return ReferenceNullCalibrator.from_trajectories(
        paths,
        template=template,
        includes_t0=False,
    )


# ── Moment-orthogonal quadratic-envelope e-processes (arXiv:2611.01637) ──


@dataclass(slots=True)
class QuadraticEnvelopeStep:
    """Audit record for one observation in ``QuadraticEnvelopeEProcess``."""

    step: int
    value: float
    linear_combo: float
    variance_proxy: float
    bias_penalty: float
    factor: float
    wealth: float
    max_wealth: float
    anytime_p: float
    rejected: bool


class QuadraticEnvelopeEProcess:
    """Moment-orthogonal quadratic-envelope e-process for unbounded location/mean testing.

    Implements Theorem 1, Proposition 1 (centering-robust factor), Proposition 2,
    and Proposition 3 (moment-orthogonal skewness-kurtosis width gain) of
    Zabolotnii (Nov 2026, https://arxiv.org/abs/2611.01637):

    Given observations ``X_t in (-inf, +inf)`` on unbounded support with null
    location ``null_mean = m_0`` and predictable variance bound ``sigma_0^2``:

    1. **First-order mode (``kurtosis_bound=None``):**
       Score ``phi_t = (X_t - m_0,)`` with ``F_bar = diag(sigma_0^2)``.
       Tests ``H_0: E_P[X_t - m_0 | F_{t-1}] <= bias_radius`` (when ``two_sided=False``)
       or ``|E_P[X_t - m_0 | F_{t-1}]| <= bias_radius`` (when ``two_sided=True``)
       subject to ``E_P[(X_t - m_0)^2 | F_{t-1}] <= sigma_0^2``.

    2. **Moment-orthogonal skewness-kurtosis mode (``kurtosis_bound = kappa > 1 + gamma_1^2``):**
       Uses the orthogonal 2-vector score
           ``phi_{t,1} = X_t - m_0``,
           ``phi_{t,2} = (X_t - m_0)^2 - sigma_0^2 - gamma_1 * sigma_0 * (X_t - m_0)``,
       where ``gamma_1 = mu_3 / sigma_0^3`` is standardized skewness and
       ``E_P[(X_t - m_0)^4 | F_{t-1}] <= kappa * sigma_0^4``. Under ``P_0``,
       ``E_0[phi_{t,1} * phi_{t,2}] == 0`` identically and
       ``F_bar = diag(sigma_0^2, sigma_0^4 * (kappa - 1 - gamma_1^2))``.

    3. **Strictly positive quadratic-envelope e-factor (no score clipping):**
       For predictable ``lambda_t``, let ``h_t = lambda_t^T phi_t``,
       ``v_t = lambda_t^T F_bar lambda_t``, and centering-robust penalty
       ``rho_t = sum_j r_j * |lambda_{t,j}|``. For ``c >= 0.25`` (default ``0.26``):
           ``E_{t,c}(lambda_t) = (1 + h_t + c * h_t^2) / (1 + rho_t + c * v_t)``
                              ``= ((1 + 0.5 * h_t)^2 + (c - 0.25) * h_t^2) / (1 + rho_t + c * v_t) > 0``.
       Under ``H_0``, ``E_0[E_{t,c}(lambda_t) | F_{t-1}] <= 1`` identically across all
       unbounded distributions satisfying the stated conditional moment bounds, so
       ``M_t = prod_{i=1}^t E_{i,c}(lambda_i)`` satisfies Ville's inequality
       ``P_0(exists t >= 1 : M_t >= 1 / alpha) <= alpha``.
    """

    def __init__(
        self,
        *,
        null_mean: float = 0.0,
        variance_bound: float = 1.0,
        alpha: float = 0.05,
        skewness: float = 0.0,
        kurtosis_bound: float | None = None,
        bias_radius: float = 0.0,
        envelope_c: float = 0.26,
        max_v: float = 1.0,
        two_sided: bool = False,
        calibrator: ReferenceNullCalibrator | None = None,
    ) -> None:
        self.null_mean = _finite(null_mean, "null_mean")
        var_b = _finite(variance_bound, "variance_bound")
        if var_b <= 0.0:
            raise ValueError("variance_bound must be strictly positive")
        self.variance_bound = var_b
        self.sigma0 = math.sqrt(var_b)
        self.alpha = _alpha(alpha)
        self.skewness = _finite(skewness, "skewness")
        bias_r = _finite(bias_radius, "bias_radius")
        if bias_r < 0.0:
            raise ValueError("bias_radius must be nonnegative")
        self.bias_radius = bias_r
        c_val = _finite(envelope_c, "envelope_c")
        if c_val < 0.25:
            raise ValueError("envelope_c must be >= 0.25 for global nonnegativity")
        self.envelope_c = c_val
        mv = _finite(max_v, "max_v")
        if mv <= 0.0:
            raise ValueError("max_v must be strictly positive")
        self.max_v = mv
        self.two_sided = bool(two_sided)
        self.calibrator = calibrator

        if kurtosis_bound is None:
            self.kurtosis_bound: float | None = None
            self._f_diag: tuple[float, ...] = (var_b,)
            self._bias_vec: tuple[float, ...] = (bias_r,)
        else:
            kap = _finite(kurtosis_bound, "kurtosis_bound")
            min_kap = 1.0 + self.skewness * self.skewness
            if kap <= min_kap + 1e-9:
                raise ValueError(
                    f"kurtosis_bound must exceed Pearson lower bound 1 + skewness^2 = {min_kap:.6f}"
                )
            self.kurtosis_bound = kap
            f22 = (var_b * var_b) * (kap - min_kap)
            b2 = bias_r * bias_r + abs(self.skewness) * self.sigma0 * bias_r
            self._f_diag = (var_b, f22)
            self._bias_vec = (bias_r, b2)

        self._dim = len(self._f_diag)
        self._lambda: list[float] = [0.0] * self._dim
        self._score_sums: list[float] = [0.0] * self._dim
        self._wealth: float = 1.0
        self._max_wealth: float = 1.0
        self._steps: int = 0
        self._rejected: bool = False
        self._last_step: QuadraticEnvelopeStep | None = None

    def next_bet(self) -> tuple[float, ...]:
        """Predictable betting vector ``lambda_{t+1}`` fixed prior to step ``t + 1``."""
        return tuple(self._lambda)

    def update(self, x: float) -> QuadraticEnvelopeStep:
        """Ingest one unbounded scalar observation ``X_t`` and update wealth."""
        val = _finite(x, "x")
        centered = val - self.null_mean
        if self._dim == 1:
            phi = (centered,)
        else:
            phi2 = (
                centered * centered
                - self.variance_bound
                - self.skewness * self.sigma0 * centered
            )
            phi = (centered, phi2)

        lam = self._lambda
        h_t = math.fsum(lam[j] * phi[j] for j in range(self._dim))
        v_t = math.fsum((lam[j] * lam[j]) * self._f_diag[j] for j in range(self._dim))
        rho_t = math.fsum(abs(lam[j]) * self._bias_vec[j] for j in range(self._dim))

        # Exact nonnegative decomposition (1 + 0.5*h)^2 + (c - 0.25)*h^2:
        half_plus = 1.0 + 0.5 * h_t
        numer = half_plus * half_plus + (self.envelope_c - 0.25) * (h_t * h_t)
        denom = 1.0 + rho_t + self.envelope_c * v_t
        factor = numer / denom

        self._wealth = min(1e300, self._wealth * factor)
        if self._wealth > self._max_wealth:
            self._max_wealth = self._wealth
        self._steps += 1
        t = self._steps

        if self.calibrator is not None:
            step_rej = self.calibrator.rejects_at(t, self._wealth, self.alpha)
        else:
            step_rej = self._wealth >= (1.0 / self.alpha)
        if step_rej:
            self._rejected = True

        # Predictable local-Kelly + soft-thresholding update for step t + 1 (Prop. 2 & 4):
        shrink_denom = t + 2.0
        cand_lam: list[float] = [0.0] * self._dim
        cand_v = 0.0
        for j in range(self._dim):
            self._score_sums[j] += phi[j]
            beta_hat = self._score_sums[j] / shrink_denom
            if j == 0 and not self.two_sided:
                eff = max(0.0, beta_hat - self._bias_vec[0])
            else:
                mag = max(0.0, abs(beta_hat) - self._bias_vec[j])
                eff = math.copysign(mag, beta_hat) if mag > 0.0 else 0.0
            lj = eff / self._f_diag[j]
            cand_lam[j] = lj
            cand_v += (lj * lj) * self._f_diag[j]

        if cand_v > self.max_v:
            scale = math.sqrt(self.max_v / cand_v)
            cand_lam = [lj * scale for lj in cand_lam]
        self._lambda = cand_lam

        rec = QuadraticEnvelopeStep(
            step=t,
            value=val,
            linear_combo=h_t,
            variance_proxy=v_t,
            bias_penalty=rho_t,
            factor=factor,
            wealth=self._wealth,
            max_wealth=self._max_wealth,
            anytime_p=min(1.0, 1.0 / max(self._max_wealth, 1.0)),
            rejected=self._rejected,
        )
        self._last_step = rec
        return rec

    @property
    def wealth(self) -> float:
        return self._wealth

    @property
    def max_wealth(self) -> float:
        return self._max_wealth

    @property
    def anytime_p(self) -> float:
        return min(1.0, 1.0 / max(self._max_wealth, 1.0))

    @property
    def rejected(self) -> bool:
        return self._rejected

    @property
    def steps(self) -> int:
        return self._steps

    def summary(self) -> dict[str, object]:
        return {
            "steps": self._steps,
            "null_mean": self.null_mean,
            "variance_bound": self.variance_bound,
            "skewness": self.skewness,
            "kurtosis_bound": self.kurtosis_bound,
            "bias_radius": self.bias_radius,
            "alpha": self.alpha,
            "wealth": self._wealth,
            "max_wealth": self._max_wealth,
            "anytime_p": self.anytime_p,
            "rejected": self._rejected,
            "next_bet": tuple(round(v, 6) for v in self._lambda),
            "method": (
                "moment-orthogonal-quadratic-envelope-eprocess"
                if self._dim == 2
                else "quadratic-envelope-variance-eprocess"
            ),
        }
