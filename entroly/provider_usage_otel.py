"""Content-free provider accounting for an operator-configured OTEL meter.

No exporter, endpoint, background worker, or SDK is configured here. The proxy
calls this only after a new durable usage event has been committed.
"""

from __future__ import annotations

import logging
import os

from .usage_ledger import UsageEvent

_TRUE = frozenset({"1", "true", "yes", "on"})


def emit_provider_usage(event: UsageEvent, *, operation: str = "chat") -> None:
    """Best-effort metrics; the local ledger remains the accounting authority."""
    if any(os.environ.get(key, "").strip().lower() in _TRUE for key in (
        "ENTROLY_AIR_GAP", "ENTROLY_DISABLE_TELEMETRY",
    )):
        return
    try:
        from opentelemetry import metrics

        meter = metrics.get_meter("entroly.provider_usage")
        attributes = {
            "gen_ai.provider.name": {"gemini": "gcp.gemini"}.get(event.provider, event.provider),
            "gen_ai.operation.name": operation,
            "gen_ai.request.model": event.model,
        }
        # Aggregated provider usage has no reliable modality breakdown.
        token_attributes = {**attributes, "gen_ai.token.modality": "unknown"}
        usage = event.usage
        for category, count in (
            ("input_tokens", usage.total_input_tokens),
            ("output_tokens", usage.output_tokens),
            ("cache_read.input_tokens", usage.cache_read_tokens),
            ("cache_write.input_tokens", usage.cache_write_tokens),
        ):
            if count > 0:
                meter.create_counter(
                    f"gen_ai.client.inference.usage.{category}", unit="{token}",
                ).add(count, token_attributes)
        priced = bool(event.pricing_source) and not event.pricing_source.startswith("unpriced:")
        meter.create_counter("entroly.provider.requests", unit="{request}").add(
            1, {**attributes, "entroly.pricing.status": "priced" if priced else "unpriced"},
        )
        if priced:
            meter.create_counter("entroly.provider.cost", unit="USD").add(
                event.cost_micro_usd / 1_000_000, attributes,
            )
    except Exception:
        # Missing API, broken exporters, or SDK errors cannot lose accounting
        # or interrupt the provider response. A later event can try again.
        logging.getLogger(__name__).debug("Provider usage metrics unavailable")
