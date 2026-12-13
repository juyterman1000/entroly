"""A removed gateway must not replay or modify a legacy delivery database."""
import importlib
import sqlite3

import pytest


@pytest.mark.parametrize("name", ["slack_gateway", "discord_gateway", "telegram_gateway", "event_delivery"])
def test_legacy_queue_is_not_opened(name, tmp_path, monkeypatch):
    db = tmp_path / "delivery.sqlite3"
    db.write_bytes(b"synthetic legacy queue")
    monkeypatch.setenv("ENTROLY_DELIVERY_DB", str(db))
    def unexpected(*args, **kwargs):
        pytest.fail("retired delivery path must never open a database")
    monkeypatch.setattr(sqlite3, "connect", unexpected)
    with pytest.raises(ModuleNotFoundError) as exc:
        importlib.import_module("entroly.integrations." + name)
    assert exc.value.name == "entroly.integrations." + name
    assert db.read_bytes() == b"synthetic legacy queue"
    assert list(tmp_path.iterdir()) == [db]
