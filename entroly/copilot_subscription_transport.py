"""Retired credential forwarding adapter. No credential lookup or network access."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

class CopilotSubscriptionAuthError(RuntimeError):
    pass

@dataclass(frozen=True, slots=True)
class CopilotProviderCredential:
    """Explicit data type only, not a credential store."""
    token: str
    api_origin: str
    integration_id: str = ""

class CopilotTokenManager:
    def __init__(self, *args: Any, **kwargs: Any):
        raise CopilotSubscriptionAuthError("Provider credential forwarding has been removed")

def install_copilot_subscription_transport() -> bool:
    raise CopilotSubscriptionAuthError("Provider credential forwarding has been removed")

__all__ = ["CopilotProviderCredential", "CopilotSubscriptionAuthError", "CopilotTokenManager",
           "install_copilot_subscription_transport"]
