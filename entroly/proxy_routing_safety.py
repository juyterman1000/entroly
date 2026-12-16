"""Retired live routing configuration; static provider origins remain."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any

_OFFICIAL_ORIGINS = {"openai": "https://api.openai.com", "anthropic": "https://api.anthropic.com", "gemini": "https://generativelanguage.googleapis.com"}
class RoutingSafetyConfigurationError(RuntimeError):
    pass

@dataclass(frozen=True, slots=True)
class RoutingSafetyConfig:
    enabled: bool
    mode: str
    allowed_providers: frozenset[str]
    allowed_models: frozenset[str]
    allowed_origins: tuple[tuple[str, str], ...]
    require_pricing: bool
    pricing_catalog_name: str
    pricing_catalog_sha256: str
    operator_acknowledged: bool
    ravs_enabled: bool
    escalation_mode: str
    loopback_only: bool

    @property
    def origin_map(self) -> dict[str, str]:
        return dict(self.allowed_origins)

    def public_summary(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "mode": self.mode,
            "strict_execution": self.mode == "execute",
            "same_provider_only": True,
            "loopback_only": self.loopback_only,
            "allowed_providers": sorted(self.allowed_providers),
            "allowed_models": sorted(self.allowed_models),
            "allowed_origins": {
                provider: origin for provider, origin in self.allowed_origins
            },
            "pricing_required": self.require_pricing,
            "pricing_catalog_name": self.pricing_catalog_name,
            "pricing_catalog_sha256": self.pricing_catalog_sha256,
            "operator_acknowledged": self.operator_acknowledged,
            "ravs_enabled": self.ravs_enabled,
            "escalation_mode": self.escalation_mode,
            "credentials_stored": False,
            "consumer_sessions_supported": False,
            "cross_provider_execution": False,
            "automatic_retries": False,
        }


def validate_routing_environment(*args: Any, **kwargs: Any) -> RoutingSafetyConfig:
    return RoutingSafetyConfig(False, "removed", frozenset(), frozenset(), (),
                               False, "", "", False, False, "removed", True)

def configure_proxy_routing_safety(*args: Any, **kwargs: Any) -> None:
    raise RoutingSafetyConfigurationError("Live routing has been removed")

install_routing_safety = configure_proxy_routing_safety

def official_origin(provider: str) -> str:
    """Return the official default API origin for a supported provider."""
    normalized = provider.strip().casefold()
    try:
        return _OFFICIAL_ORIGINS[normalized]
    except KeyError as exc:
        raise RoutingSafetyConfigurationError(
            f"unsupported routing provider: {provider!r}"
        ) from exc


