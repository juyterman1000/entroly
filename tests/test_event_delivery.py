"""Regression for physical removal of the durable delivery queue."""
from importlib.util import find_spec
from pathlib import Path


def test_durable_delivery_implementation_is_absent():
    assert find_spec("entroly.integrations.event_delivery") is None
    root = Path(__file__).resolve().parents[1]
    assert not (root / "entroly/integrations/event_delivery.py").exists()
