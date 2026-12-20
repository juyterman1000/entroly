"""`entroly benchmark` must not count an empty selection as a saving.

On a small project two of its three queries selected nothing, each was booked
as "100%" saved, and the summary said "Average reduction vs. 32K dump: 97%"
for a 357-token repository.
"""

from __future__ import annotations

from types import SimpleNamespace

from entroly import cli


def _run(monkeypatch, capsys, used_by_query, total=357):
    queries = iter(used_by_query)

    class Engine:
        _use_rust = True
        _rust = SimpleNamespace(stats=lambda: {"session": {"total_tokens_tracked": total}})

        def advance_turn(self):
            pass

        def optimize_context(self, token_budget, query):
            used = next(queries)
            return {"selected_fragments": [{"token_count": used}] if used else []}

    monkeypatch.setattr("entroly.server.EntrolyEngine", Engine)
    monkeypatch.setattr("entroly.auto_index.auto_index", lambda _engine: None)
    cli.cmd_benchmark(SimpleNamespace(budget=4096, compare_baseline=False))
    return capsys.readouterr().out


def test_queries_that_select_nothing_are_misses(monkeypatch, capsys):
    out = _run(monkeypatch, capsys, [30, 0, 0])
    assert "miss" in out
    assert "100%" not in out
    assert "vs. whole repository (357 tokens): 91%" in out
    assert "over 1 of 3 queries; 2 queries selected nothing" in out
    assert "32K dump" not in out


def test_no_selection_at_all_reports_no_reduction(monkeypatch, capsys):
    out = _run(monkeypatch, capsys, [0, 0, 0])
    assert "no reduction to report" in out
    assert "Average reduction" not in out


def test_large_repositories_still_compare_against_the_32k_dump(monkeypatch, capsys):
    out = _run(monkeypatch, capsys, [4000, 4000, 4000], total=500_000)
    assert "vs. 32K dump: 87%" in out
