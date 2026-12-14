"""Synthetic, content-free contract tests for the stateless governor."""

import ast
import builtins
import logging
import os
import socket
import sqlite3
import subprocess
from dataclasses import fields
from pathlib import Path

import pytest

from entroly import reasoning_governor as g


def observation(uncached=100, reasoning=100, progress=True, repeated=False):
    return g.ReasoningObservation(
        g.ReasoningUsage(uncached, 500, reasoning, reasoning), progress, repeated
    )


def test_normalized_provider_counts_are_not_double_counted():
    usage = g.ReasoningUsage.from_openai_counts(
        input_tokens=1000, cached_tokens=800, output_tokens=500, reasoning_tokens=300
    )
    assert usage == g.ReasoningUsage(200, 800, 500, 300)
    missing = g.ReasoningUsage.from_openai_counts(input_tokens=1000, output_tokens=500)
    assert missing.uncached_input is None
    assert missing.reasoning is None


@pytest.mark.parametrize("kwargs", [
    {"input_tokens": 5, "cached_tokens": 6},
    {"output_tokens": 5, "reasoning_tokens": 6},
    {"input_tokens": True},
    {"cached_tokens": -1},
    {"reasoning_tokens": 0.5},
    {"output_tokens": 2**63},
    {"input_tokens": "secret"},
])
def test_invalid_provider_counters_fail_without_echo(kwargs):
    with pytest.raises(ValueError) as error:
        g.ReasoningUsage.from_openai_counts(**kwargs)
    assert "secret" not in str(error.value)


def test_uncached_and_reasoning_spikes_are_not_assumed_waste():
    window = (observation(),) * 4 + (observation(10000, 10000),)
    decision = g.assess_persistent_reasoning(window)
    assert decision.action is g.ReasoningAction.OBSERVE
    assert set(decision.signals) == {
        g.ReasoningSignal.UNCACHED_SPIKE, g.ReasoningSignal.REASONING_SPIKE
    }


def test_cache_reads_do_not_trigger_uncached_spike():
    high_cache = g.ReasoningObservation(g.ReasoningUsage(100, 100000, 100, 100), True, False)
    assert g.assess_persistent_reasoning((observation(),) * 4 + (high_cache,)).action is (
        g.ReasoningAction.CONTINUE
    )


def test_verified_stalled_loop_and_recovery():
    stalled = observation(progress=False, repeated=True)
    window = (observation(),) * 3 + (stalled,) * 3
    assert g.assess_persistent_reasoning(window).action is g.ReasoningAction.REVIEW
    assert g.ReasoningSignal.STALLED_LOOP in g.assess_persistent_reasoning(window).signals
    assert g.assess_persistent_reasoning(window + (observation(),)).action is (
        g.ReasoningAction.CONTINUE
    )


@pytest.mark.parametrize("progress,repeated", [(True, True), (None, True), (False, None), (False, False)])
def test_iteration_or_unknown_is_not_a_verified_loop(progress, repeated):
    window = (observation(),) * 3 + (observation(progress=progress, repeated=repeated),) * 3
    decision = g.assess_persistent_reasoning(window)
    assert decision.action is not g.ReasoningAction.REVIEW
    assert g.ReasoningSignal.STALLED_LOOP not in decision.signals


def test_no_history_and_explicit_host_budget():
    assert g.assess_persistent_reasoning(()).action is g.ReasoningAction.OBSERVE
    result = g.assess_persistent_reasoning((), budget_exhausted=True)
    assert result.action is g.ReasoningAction.REVIEW
    assert g.ReasoningSignal.BUDGET_EXHAUSTED in result.signals


def test_unknown_counters_do_not_create_spikes():
    missing = g.ReasoningObservation(g.ReasoningUsage(), None, None)
    result = g.assess_persistent_reasoning((missing,) * 4 + (observation(10000, 10000),))
    assert result.signals == (g.ReasoningSignal.INSUFFICIENT_EVIDENCE,)


def test_historical_outlier_does_not_mask_new_spike():
    window = (observation(), observation(500000, 500000), observation(), observation(10000, 10000))
    assert g.ReasoningSignal.REASONING_SPIKE in g.assess_persistent_reasoning(window).signals


def test_small_counts_do_not_trigger_noise():
    window = (observation(0, 0),) * 3 + (observation(20, 20),)
    assert g.assess_persistent_reasoning(window).action is g.ReasoningAction.CONTINUE


def test_closed_input_shape_and_bounded_window():
    assert {field.name for field in fields(g.ReasoningObservation)} == {"usage", "progress", "repeated"}
    assert {field.name for field in fields(g.ReasoningDecision)} == {"action", "signals"}
    for invalid in ([observation()], (observation(),) * 33, ("secret",), ({"prompt": "secret"},)):
        with pytest.raises(ValueError):
            g.assess_persistent_reasoning(invalid)
    with pytest.raises(ValueError):
        g.ReasoningObservation(g.ReasoningUsage(), progress=1)
    with pytest.raises(ValueError):
        g.assess_persistent_reasoning((), loop_window=True)


def test_no_io_no_logging_no_cross_call_state(monkeypatch, capsys):
    window = (observation(),) * 4 + (observation(10000, 10000, False, True),)
    empty_before = g.assess_persistent_reasoning(())
    state_before = {k: id(v) for k, v in vars(g).items()}

    def forbidden(*args, **kwargs):
        pytest.fail("governor attempted an I/O or logging operation")

    with monkeypatch.context() as patch:
        for obj, name in (
            (builtins, "open"), (builtins, "print"), (os, "open"), (socket, "socket"),
            (socket, "create_connection"), (sqlite3, "connect"), (subprocess, "Popen"),
            (logging.Logger, "_log"), (Path, "write_text"), (Path, "write_bytes"),
        ):
            patch.setattr(obj, name, forbidden)
        for _ in range(10):
            assert g.assess_persistent_reasoning(window).action is g.ReasoningAction.OBSERVE
        assert g.assess_persistent_reasoning(()) == empty_before
    assert {k: id(v) for k, v in vars(g).items()} == state_before
    assert capsys.readouterr() == ("", "")


def test_module_dependency_boundary():
    # This pure module must not import any existing stateful Entroly service.
    tree = ast.parse(Path(g.__file__).read_text(encoding="utf-8"))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            imports.add(node.module)
    assert imports <= {"__future__", "dataclasses", "enum"}
