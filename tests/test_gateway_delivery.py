"""The retired notification gateway implementations must not be importable."""
from importlib.util import find_spec

import pytest


@pytest.mark.parametrize("name", ["slack_gateway", "discord_gateway", "telegram_gateway"])
def test_notification_gateway_is_absent(name):
    assert find_spec("entroly.integrations." + name) is None
