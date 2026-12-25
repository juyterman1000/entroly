"""Host-selected, session-scoped policy for closed RSI. No mode switch via MCP."""

from __future__ import annotations

from enum import Enum
import os


class RSIMode(str, Enum):
    OBSERVE = "observe"
    ADAPTIVE = "adaptive"
    RESEARCH = "research"

    @property
    def serves(self) -> bool:
        return self is RSIMode.ADAPTIVE

    @property
    def candidate_limit(self) -> int:
        return 24 if self is RSIMode.RESEARCH else 4

    def status(self) -> dict:
        return dict(
            mode=self.value,
            serving=self.serves,
            verification_order_limit=self.candidate_limit,
            verification_observation_limit=128,
            verification_storage="session",
            extra_model_calls=0,
            automatic_limits=dict(calls=0, tokens=0, microusd=0),
        )


def resolve_mode(explicit=None) -> RSIMode:
    """Resolve once per host session. Invalid inputs never grant serving."""
    if explicit is None:
        explicit = os.environ.get("ENTROLY_RSI_MODE")
    if explicit is None:
        return RSIMode.ADAPTIVE
    if isinstance(explicit, RSIMode):
        return explicit
    if type(explicit) is str:
        try:
            return RSIMode(explicit.strip().lower())
        except ValueError:
            pass
    raise ValueError("RSI mode must be observe, adaptive or research")
