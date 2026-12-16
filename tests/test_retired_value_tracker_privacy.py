"""The retired tracker has no history or filesystem access."""
from pathlib import Path

import pytest

from entroly.value_tracker import ValueTracker, estimate_cost, get_tracker


def test_value_tracking_is_unavailable_and_cannot_read_legacy_files(tmp_path, monkeypatch):
    old = tmp_path / "value_tracker.json"
    old.write_text('{"synthetic": "historical"}', encoding="utf-8")
    def deny(*args, **kwargs):
        pytest.fail("retired tracker touched a filesystem path")
    with monkeypatch.context() as mp:
        for method in ("mkdir", "read_text", "write_text", "read_bytes", "write_bytes"):
            mp.setattr(Path, method, deny)
        tracker = ValueTracker(tmp_path)
        tracker.record(123, model="synthetic")
        tracker.record_event("synthetic", "not retained")
        assert tracker.get_value_receipt()["measurement_available"] is False
        assert tracker.get_activity() == []
        assert not tracker.get_evolution_budget()["can_evolve"]
        assert tracker.record_evolution_spend(1)["status"] == "rejected"
        assert estimate_cost(1000, "gpt-4o") == 0.0025
        assert get_tracker() is not get_tracker()
    assert old.read_text(encoding="utf-8") == '{"synthetic": "historical"}'
    assert list(tmp_path.iterdir()) == [old]
