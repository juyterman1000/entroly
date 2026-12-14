"""Static pricing arithmetic and retired value-tracking compatibility."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any


# ── Per-model pricing (USD per 1K tokens, input + output) ────────────────
#
# Output-aware: input and output tokens are priced separately (output is
# typically 3–5× input). Context-compression savings are input-priced;
# response-distillation savings are output-priced — pass
# estimate_cost(..., kind="output") for the latter.
#
# Bundled dated rates only; no external pricing lookup or cache.
_PRICING_AS_OF = "2026-10"

_MODEL_PRICING: dict[str, dict[str, float]] = {
    # OpenAI
    "gpt-4o": {"input": 0.0025, "output": 0.01},
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "gpt-4-turbo": {"input": 0.01, "output": 0.03},
    "gpt-4": {"input": 0.03, "output": 0.06},
    "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
    "o1": {"input": 0.015, "output": 0.06},
    "o1-mini": {"input": 0.003, "output": 0.012},
    "o1-pro": {"input": 0.015, "output": 0.06},
    "o3": {"input": 0.01, "output": 0.04},
    "o3-mini": {"input": 0.0011, "output": 0.0044},
    "o4-mini": {"input": 0.0011, "output": 0.0044},
    # Anthropic. Longest prefix wins, so the dated Opus 4 / 4.1 ids keep the
    # $15 card while Opus 4.5 and later -- repriced to $5/$25 -- match their own
    # rows. Verified against platform.claude.com/docs/en/about-claude/pricing
    # on 2026-10-31. Haiku 5.5 bills 5x above a 100K-token prompt; savings are
    # priced at the base rate, the conservative choice when prompt size is not
    # known at the point a saving is recorded.
    "claude-opus-4": {"input": 0.015, "output": 0.075},
    "claude-opus-4-5": {"input": 0.005, "output": 0.025},
    "claude-opus-4-6": {"input": 0.005, "output": 0.025},
    "claude-opus-4-7": {"input": 0.005, "output": 0.025},
    "claude-opus-4-8": {"input": 0.005, "output": 0.025},
    "claude-sonnet-4": {"input": 0.003, "output": 0.015},
    "claude-haiku-4": {"input": 0.0008, "output": 0.004},
    "claude-haiku-4-5": {"input": 0.001, "output": 0.005},
    "claude-fable-5-1": {"input": 0.01, "output": 0.05},
    "claude-opus-5": {"input": 0.005, "output": 0.025},
    "claude-opus-5-5": {"input": 0.004, "output": 0.02},
    "claude-sonnet-5": {"input": 0.002, "output": 0.01},
    "claude-haiku-5-5": {"input": 0.0001, "output": 0.0005},
    "claude-3-5-sonnet": {"input": 0.003, "output": 0.015},
    "claude-3-5-haiku": {"input": 0.0008, "output": 0.004},
    # Google
    "gemini-2.5-pro": {"input": 0.00125, "output": 0.005},
    "gemini-2.5-flash": {"input": 0.000075, "output": 0.0003},
    "gemini-2.0-flash": {"input": 0.0001, "output": 0.0004},
    "gemini-1.5-pro": {"input": 0.00125, "output": 0.005},
    "gemini-1.5-flash": {"input": 0.000075, "output": 0.0003},
    # Moonshot AI. Published list rates, per 1K: K3 is $3.00/M in, $15.00/M
    # out. The $0.30/M cache-hit rate is not modelled -- Entroly prices the
    # tokens it can observe being sent, and cache state is the provider's.
    "kimi-k3": {"input": 0.003, "output": 0.015},
    # Z.ai / Zhipu GLM-5. Flash is the cheap sibling flagship traffic can be
    # routed to, which is the pairing RAVS looks for.
    "glm-5.3-flash": {"input": 0.00015, "output": 0.0005},
    "glm-5.3": {"input": 0.0014, "output": 0.0044},
}

_DEFAULT_PRICING = {"input": 0.003, "output": 0.009}  # conservative fallback

# Backward-compat: input-only view for any legacy reader / test.
_MODEL_COSTS_PER_1K = {k: v["input"] for k, v in _MODEL_PRICING.items()}
_DEFAULT_COST_PER_1K = _DEFAULT_PRICING["input"]

# Aliases so old/new Anthropic names map to the same rate as the JS runtime.
_MODEL_ALIASES = {
    "claude-3-opus": "claude-opus-4",
    "claude-3-sonnet": "claude-sonnet-4",
    "claude-3-haiku": "claude-haiku-4",
    "claude-3.5-sonnet": "claude-3-5-sonnet",
    "claude-3.5-haiku": "claude-3-5-haiku",
}

# ── Evolution Budget Guardrail ──────────────────────────────────────────
# The evolution daemon may spend only τ% of provider-classified modeled cost
# avoidance on LLM synthesis. Local-only and legacy estimates cannot fund it.
# Budget(t) = τ · S_provider(t) − C_spent(t).
EVOLUTION_TAX_RATE = 0.05


def _pricing() -> dict[str, Any]:
    """Return a fresh copy of bundled constants; never inspect files or environment."""
    return {"as_of": _PRICING_AS_OF, "source": "bundled",
            "default": dict(_DEFAULT_PRICING),
            "models": {k: dict(v) for k, v in _MODEL_PRICING.items()}}


def reset_pricing_cache() -> None:
    """No cache exists."""


def pricing_provenance() -> dict[str, str]:
    """Where the active rates come from — for audit/report surfaces."""
    p = _pricing()
    return {"as_of": str(p.get("as_of", _PRICING_AS_OF)), "source": str(p.get("source", "bundled"))}


def _normalise_model(model: str) -> str:
    """Lower-case ``model`` and map it onto the catalog's naming.

    Gateways name Anthropic models with a provider prefix: Bedrock uses
    ``anthropic.claude-opus-5-5`` (and region forms such as
    ``us.anthropic.claude-opus-5-5``), routers use ``anthropic/claude-...``.
    Those priced at the $3 default, so a saving on Haiku 5.5 read 30x too high.
    Only a prefix ending in ``anthropic.`` or ``anthropic/`` is stripped, so an
    unrelated model that merely contains ``claude-`` is not re-priced.
    """
    normalized = model.lower()
    for marker in ("anthropic.", "anthropic/"):
        cut = normalized.rfind(marker)
        if cut != -1 and normalized[cut + len(marker):].startswith("claude-"):
            normalized = normalized[cut + len(marker):]
            break
    for alias, canonical in _MODEL_ALIASES.items():
        if normalized.startswith(alias):
            normalized = canonical + normalized[len(alias):]
            break
    return normalized


def _has_priced_model(model: str) -> bool:
    """Return whether the active catalog explicitly prices ``model``."""
    if not model:
        return False
    pricing = _pricing()
    normalized = _normalise_model(model)
    return any(
        normalized.startswith(prefix)
        for prefix in pricing.get("models", {})
    )


def routing_delta_usd(
    original_model: str, chosen_model: str, tokens_in: int, tokens_out: int = 0
) -> float:
    """USD difference between serving a request on ``original`` vs ``chosen``.

    Priced on both rates, because routing changes the cost of the response as
    well as the prompt -- input-only would understate a swap on a long
    generation, which is exactly where routing pays best.

    Returns 0.0 when either model is unpriced rather than guessing. An
    unrecognised model already falls back to a default rate for display
    purposes, but a *difference* between two defaults is structurally zero and
    reporting it as a saving would invent money from a missing catalog entry.
    """
    if not original_model or not chosen_model:
        return 0.0
    if not (_has_priced_model(original_model) and _has_priced_model(chosen_model)):
        return 0.0
    delta = (
        estimate_cost(max(0, int(tokens_in)), original_model, "input")
        - estimate_cost(max(0, int(tokens_in)), chosen_model, "input")
        + estimate_cost(max(0, int(tokens_out)), original_model, "output")
        - estimate_cost(max(0, int(tokens_out)), chosen_model, "output")
    )
    return round(delta, 6) if delta > 0 else 0.0


def estimate_cost(tokens_saved: int, model: str = "", kind: str = "input") -> float:
    """Estimate USD saved for ``tokens_saved`` tokens of a model.

    ``kind`` selects the rate: ``"input"`` (default — context-compression
    savings) or ``"output"`` (response-distillation savings). Longest-prefix
    match avoids 'gpt-4o' eating 'gpt-4o-mini'; aliases map old/new names to one
    rate. Rates come only from bundled constants. Unknown models use the bundled fallback.
    """
    pricing = _pricing()
    rates = dict(pricing["default"])
    if model:
        m = _normalise_model(model)
        # Longest prefix wins.
        for prefix in sorted(pricing["models"].keys(), key=len, reverse=True):
            if m.startswith(prefix):
                rates = pricing["models"][prefix]
                break
    rate = rates.get(kind)
    if rate is None:
        rate = rates.get("input", _DEFAULT_PRICING["input"])
    return (tokens_saved / 1000.0) * float(rate)


def _day_key(ts: float | None = None) -> str:
    """Return YYYY-MM-DD for a timestamp (or now)."""
    t = time.gmtime(ts or time.time())
    return f"{t.tm_year:04d}-{t.tm_mon:02d}-{t.tm_mday:02d}"


def _week_key(ts: float | None = None) -> str:
    """Return YYYY-WNN for a timestamp (or now)."""
    t = time.gmtime(ts or time.time())
    # ISO week number
    import datetime
    dt = datetime.date(t.tm_year, t.tm_mon, t.tm_mday)
    iso = dt.isocalendar()
    return f"{iso[0]:04d}-W{iso[1]:02d}"


def _month_key(ts: float | None = None) -> str:
    """Return YYYY-MM for a timestamp (or now)."""
    t = time.gmtime(ts or time.time())
    return f"{t.tm_year:04d}-{t.tm_mon:02d}"


class ValueTracker:
    """Retired compatibility surface; never records, reads or aggregates input."""

    __slots__ = ()

    def __init__(self, data_dir: Path | None = None):
        pass

    def record(self, *args: Any, **kwargs: Any) -> None:
        pass

    record_event = record
    record_hallucination_blocked = record
    record_routing_saving = record
    record_routing_opportunity = record
    record_belief_conditioning = record

    def reload_if_changed(self) -> bool:
        return False

    def get_activity(self, last_n: int = 50) -> list:
        return []

    get_daily = get_activity
    get_weekly = get_activity
    get_monthly = get_activity

    def get_lifetime(self) -> dict[str, Any]:
        return {"status": "removed", "measurement_available": False}

    get_session = get_lifetime

    def get_confidence(self) -> dict[str, Any]:
        return {"status": "removed", "measurement_available": False,
                "confidence": None, "coverage_pct": None,
                "session": self.get_session(), "today": self.get_session(),
                "lifetime": self.get_lifetime()}

    def get_trends(self) -> dict[str, Any]:
        return {"status": "removed", "measurement_available": False,
                "daily": [], "weekly": [], "monthly": [], "activity": [],
                "lifetime": self.get_lifetime(), "session": self.get_session()}

    def get_value_receipt(self) -> dict[str, Any]:
        return {"schema_version": "entroly.value-receipt.v1",
                "status": "removed", "measurement_available": False,
                "reason": "Runtime value tracking has been removed",
                "pricing": pricing_provenance()}

    def get_evolution_budget(self) -> dict[str, Any]:
        return {"status": "removed", "available_usd": 0.0,
                "total_earned_usd": 0.0, "total_spent_usd": 0.0,
                "can_evolve": False, "tax_rate": EVOLUTION_TAX_RATE}

    def record_evolution_spend(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"status": "rejected", "remaining_usd": 0.0,
                "reason": "runtime_value_tracking_removed"}


def get_tracker() -> ValueTracker:
    """Return a stateless retired compatibility object, not a singleton."""
    return ValueTracker()
