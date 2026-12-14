"""Legacy host-side PAC-KV adapter without owned prompt/cache history.

The strict numerical core is separate. This adapter receives content only for
the duration of an explicit call. Warmth is a caller-verified assumption, never
inferred from an identity or retained digest, and never proof of billing savings.
"""
from __future__ import annotations

from typing import Any

from .pac_kv import PACKVEngine, PACReceipt, PACResult, get_provider_grid


class CacheAligner:
    """Retain configuration only; preserve caller-owned cache optimization."""

    __slots__ = ("_default_provider",)

    def __init__(
        self,
        similarity_threshold: float = 0.90,
        max_clients: int = 100,
        default_provider: str = "generic",
    ):
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between zero and one")
        if max_clients < 1:
            raise ValueError("max_clients must be at least one")
        self._default_provider = default_provider

    def align(
        self, client_key: str, context: str, *,
        host_verified_same_context: bool | None = None,
    ) -> tuple[str, bool]:
        """Always return current content, never reuse an owned historical copy."""
        if not client_key:
            raise ValueError("client_key is required")
        if not isinstance(context, str):
            raise TypeError("context must be a string")
        if host_verified_same_context is not None and type(host_verified_same_context) is not bool:
            raise ValueError("host verification must be bool or None")
        return context, host_verified_same_context is True

    def align_prompt(
        self, client_key: str, prefix: str, dynamic_tail: str = "", *,
        provider: str | None = None, target_budget: int | None = None,
        base_price_per_million: float = 3.0,
        cached_read_price_per_million: float | None = None,
        host_verified_warm: bool | None = None,
    ) -> PACResult:
        """Compute a projected plan; the host must verify exact prefix and scope.

        A provider cache hit cannot be inferred from this result. No previous
        prompt, client identifier, hash, receipt or usage history is retained.
        """
        if not client_key:
            raise ValueError("client_key is required")
        if host_verified_warm is not None and type(host_verified_warm) is not bool:
            raise ValueError("host verification must be bool or None")
        return PACKVEngine(default_provider=self._default_provider).process(
            prefix, dynamic_tail, provider=provider or self._default_provider,
            target_budget=target_budget, is_warm=host_verified_warm is True,
            base_price_per_million=base_price_per_million,
            cached_read_price_per_million=cached_read_price_per_million,
        )

    def invalidate(self, client_key: str) -> None:
        """Compatibility no-op; the host owns all cache invalidation."""

    def stats(self) -> dict[str, Any]:
        return {
            "active_clients": 0,
            "measurement_available": False,
            "match_policy": "host_verified_no_owned_history",
            "default_provider": self._default_provider,
        }


__all__ = ["CacheAligner", "PACKVEngine", "PACReceipt", "PACResult", "get_provider_grid"]
