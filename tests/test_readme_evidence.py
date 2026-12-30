"""Protect the public replay and its separation of check order and completeness."""

import json
import os
from pathlib import Path
from unittest.mock import patch

from benchmarks.readme_evidence import OUTPUT, generate
from entroly.rsi_modes import RSIMode, resolve_mode


def test_default_and_adaptive_order():
    with patch.dict(os.environ):
        os.environ.pop("ENTROLY_RSI_MODE", None)
        assert resolve_mode() is RSIMode.ADAPTIVE
    result = generate()
    assert result == json.loads(OUTPUT.read_text(encoding="utf-8"))
    verification = result["verification"]
    assert verification["checks_per_artifact_per_mode"] == 96
    assert verification["blocked_per_mode"] == 33
    assert verification["accepted_per_mode"] == 2
    assert verification["extra_model_calls"] == 0
    cases = verification["cases"]
    served = [c for c in cases if c["stage"] == "served"]
    assert len(served) == 16
    pairs = {tuple(c["pair"]) for c in cases if c["stage"] in ("screen", "validation", "served")}
    assert len(pairs) == 32
    for case in served:
        assert case["fixed_first"] - case["adaptive_first"] == 64
    assert cases[-2]["stage"] == "reversal"
    assert (cases[-2]["fixed_first"], cases[-2]["adaptive_first"]) == (1, 33)
    assert verification["rollbacks"] == 1
    assert cases[-1]["adaptive_first_family"] == "grants"


def test_every_published_score_matches_the_archive():
    data = json.loads(OUTPUT.read_text(encoding="utf-8"))
    assert data["sample_size"]["archived_pairs"] == 230
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    for name, row in data["archived_scores"].items():
        base, new = row["baseline"], row["entroly"]
        expected = (
            f'| {row["budget"]:,} | {base["correct"]}/{row["n"]} | '
            f'{new["correct"]}/{row["n"]} | {base["tokens"]:,} → {new["tokens"]:,} |'
        )
        assert readme.count(expected) == 1, name
