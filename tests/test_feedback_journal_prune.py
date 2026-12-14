"""Regression coverage for retired feedback storage and explicit numeric math."""

from entroly.autotune import ComponentFeedbackBus, FeedbackJournal, component_metric_trend


def test_journal_and_bus_do_not_create_storage(tmp_path):
    target = tmp_path / "missing"
    journal = FeedbackJournal(str(target))
    bus = ComponentFeedbackBus(str(target))
    assert journal.log(weights={"w_r": 0.3}, reward=1.0, query="sensitive") is False
    assert journal.load() == []
    assert journal.prune() is False
    assert journal.count() == 0
    assert journal.stats()["measurement_available"] is False
    bus.log("component", "metric", 42.0, {"private": 1.0})
    assert bus.stats() == {}
    assert bus.get_trend("component", "metric")["measurement_available"] is False
    assert bus.suggest_adjustment("component", "metric", 0.5, (0.0, 1.0)) == 0.5
    assert not target.exists()


def test_legacy_feedback_files_untouched(tmp_path):
    old = tmp_path / "feedback_journal.jsonl"
    old.write_text("legacy data", encoding="utf-8")
    old_bus = tmp_path / "component_feedback.jsonl"
    old_bus.write_text("old metrics", encoding="utf-8")
    journal = FeedbackJournal(str(tmp_path))
    bus = ComponentFeedbackBus(str(tmp_path))
    assert journal.load() == []
    assert journal.prune() is False
    bus.log("component", "metric", 1)
    assert old.read_text(encoding="utf-8") == "legacy data"
    assert old_bus.read_text(encoding="utf-8") == "old metrics"
    assert sorted(p.name for p in tmp_path.iterdir()) == [old_bus.name, old.name]


def test_explicit_trend_keeps_no_state():
    assert component_metric_trend([1.0, 2.0])["ema"] == 1.15
    assert component_metric_trend([])["count"] == 0
