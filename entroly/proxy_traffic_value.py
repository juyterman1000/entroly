"""Explicit value arithmetic only; no runtime value tracking."""
from __future__ import annotations
from typing import Any, Mapping

_COUNTER_FIELDS = (
    "requests_observed",
    "requests_optimized",
    "tokens_received",
    "tokens_sent",
    "tokens_avoided",
    "verified_requests",
    "verification_passed",
    "recovery_invoked",
    "recovery_succeeded",
    "warm_cache_protected_tokens",
    "cache_observed",
    "cache_hits",
    "estimated_priced_requests",
    "cache_benefit_priced_requests",
    "provider_priced_requests",
    "net_saving_priced_requests",
)
#: Signed integer microdollars. The conservative net saving can be negative
#: (a request Entroly made dearer) and is summed exactly, never clamped.
_SIGNED_MICRO_FIELDS = ("net_saving_conservative_micro_usd",)
#: The one dollar figure presented as "what Entroly saved". Everything else
#: on the page is a labelled model or a provider observation.
HEADLINE_METRIC = "net_saving_conservative_usd"
_MONEY_FIELDS = (
    "estimated_value_avoided_usd",
    "measured_cache_benefit_usd",
    "provider_input_spend_usd",
)

def _nonnegative_int(value: object) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError, OverflowError):
        return 0


def _nonnegative_float(value: object) -> float:
    try:
        parsed = float(value or 0.0)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if parsed < 0.0 or parsed != parsed or parsed in {float("inf"), float("-inf")}:
        return 0.0
    return parsed


def _signed_int(value: object) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _empty_metrics() -> dict[str, int | float]:
    return {
        **{field: 0 for field in _COUNTER_FIELDS},
        **{field: 0 for field in _SIGNED_MICRO_FIELDS},
        **{field: 0.0 for field in _MONEY_FIELDS},
    }


# Initialize after _empty_metrics exists.
_SESSION_METRICS = _empty_metrics()


def _ensure_metrics(row: dict[str, Any]) -> dict[str, Any]:
    defaults = _empty_metrics()
    for key, value in defaults.items():
        row.setdefault(key, value)
    return row


def _accumulate(target: dict[str, Any], row: Mapping[str, Any]) -> None:
    for field in _COUNTER_FIELDS:
        target[field] = _nonnegative_int(target.get(field)) + _nonnegative_int(
            row.get(field)
        )
    for field in _MONEY_FIELDS:
        target[field] = round(
            _nonnegative_float(target.get(field))
            + _nonnegative_float(row.get(field)),
            6,
        )
    for field in _SIGNED_MICRO_FIELDS:
        target[field] = _signed_int(target.get(field)) + _signed_int(row.get(field))


def _finalize_metrics(row: dict[str, Any]) -> dict[str, Any]:
    received = _nonnegative_int(row.get("tokens_received"))
    avoided = _nonnegative_int(row.get("tokens_avoided"))
    requests = _nonnegative_int(row.get("requests_observed"))
    verified = _nonnegative_int(row.get("verified_requests"))
    passed = _nonnegative_int(row.get("verification_passed"))
    recovery_invoked = _nonnegative_int(row.get("recovery_invoked"))
    recovery_succeeded = _nonnegative_int(row.get("recovery_succeeded"))
    cache_observed = _nonnegative_int(row.get("cache_observed"))
    cache_hits = _nonnegative_int(row.get("cache_hits"))

    row["context_reduction_pct"] = round(100.0 * avoided / max(1, received), 2)
    row["requests_verified_pct"] = round(100.0 * verified / max(1, requests), 2)
    row["verification_pass_pct"] = (
        round(100.0 * passed / verified, 2) if verified else None
    )
    row["recovery_invoked_pct"] = round(
        100.0 * recovery_invoked / max(1, requests), 2
    )
    row["recovery_succeeded_pct"] = (
        round(100.0 * recovery_succeeded / recovery_invoked, 2)
        if recovery_invoked
        else None
    )
    row["cache_hit_request_pct"] = (
        round(100.0 * cache_hits / cache_observed, 2)
        if cache_observed
        else None
    )
    row["total_ai_value_protected_usd"] = round(
        _nonnegative_float(row.get("estimated_value_avoided_usd"))
        + _nonnegative_float(row.get("measured_cache_benefit_usd")),
        6,
    )
    # The headline. Absent (None), never $0.00, when no request in the window
    # had provider usage and a verified price: an unpriced window makes no
    # dollar claim, and the list-price model is never substituted for it.
    net_priced = _nonnegative_int(row.get("net_saving_priced_requests"))
    net_micro = _signed_int(row.get("net_saving_conservative_micro_usd"))
    row[HEADLINE_METRIC] = round(net_micro / 1_000_000.0, 6) if net_priced else None
    row["net_saving_coverage_pct"] = (
        round(100.0 * net_priced / requests, 2) if requests else None
    )
    row["headline"] = {
        "metric": HEADLINE_METRIC,
        "usd": row[HEADLINE_METRIC],
        "basis": "provider-calibrated estimate",
        "priced_requests": net_priced,
        "requests_observed": requests,
        "unpriced_requests": max(0, requests - net_priced),
    }
    return row


def record_traffic_value_receipt(*args: Any, **kwargs: Any) -> bool:
    return False

def build_traffic_value_snapshot(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return {"status": "removed", "measurement_available": False}

_session_rollup = build_traffic_value_snapshot

def _reset_session_state_for_tests(*args: Any, **kwargs: Any) -> None:
    pass

def _install_route(*args: Any, **kwargs: Any) -> None:
    return None

_TRAFFIC_VALUE_HTML = ""
