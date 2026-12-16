"""Retired official live-routing adapter."""
from .proxy_routing_safety import RoutingSafetyConfigurationError

def validate_official_routing_boundary(*args, **kwargs):
    raise RoutingSafetyConfigurationError("Live routing has been removed")

install_official_routing_guard = validate_official_routing_boundary
