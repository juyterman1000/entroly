"""No retained observation state or import-time proxy patching."""
import importlib
from entroly import proxy
from entroly.proxy_traffic_session import active_state, remember_active, remember_receipt_meta, receipt_meta


def test_retired_observers_do_not_register_or_retain():
    factory = proxy.create_proxy_app
    for name in ("proxy_gateway_shadow", "proxy_routing_authority", "proxy_routing_safety",
                 "proxy_traffic_receipt", "proxy_traffic_receipt_final", "proxy_traffic_session",
                 "proxy_traffic_value", "proxy_value_projection", "proxy_value_dashboard"):
        importlib.import_module("entroly." + name)
    assert proxy.create_proxy_app is factory
    remember_active(object())
    remember_receipt_meta("synthetic", {"secret": "synthetic"})
    assert active_state("synthetic") is None
    assert receipt_meta("synthetic") == {}
