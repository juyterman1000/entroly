"""Protect the public replay and its separation of check order and completeness."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.readme_evidence import OUTPUT, generate
from entroly.rsi_modes import RSIMode, resolve_mode


class ReadmeEvidenceTest(unittest.TestCase):
    def test_default_and_adaptive_order(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertIs(resolve_mode(), RSIMode.ADAPTIVE)
        result = generate()
        self.assertEqual(result, json.loads(OUTPUT.read_text(encoding="utf-8")))
        verification = result["verification"]
        self.assertEqual(verification["checks_per_artifact_per_mode"], 96)
        self.assertEqual(verification["blocked_per_mode"], 33)
        self.assertEqual(verification["accepted_per_mode"], 2)
        self.assertEqual(verification["extra_model_calls"], 0)
        cases = verification["cases"]
        served = [c for c in cases if c["stage"] == "served"]
        self.assertEqual(len(served), 16)
        pairs = {tuple(c["pair"]) for c in cases if c["stage"] in ("screen", "validation", "served")}
        self.assertEqual(len(pairs), 32)
        for case in served:
            self.assertEqual(case["fixed_first"] - case["adaptive_first"], 64)
        self.assertEqual(cases[-2]["stage"], "reversal")
        self.assertEqual((cases[-2]["fixed_first"], cases[-2]["adaptive_first"]), (1, 33))
        self.assertEqual(verification["rollbacks"], 1)
        self.assertEqual(cases[-1]["adaptive_first_family"], "grants")

    def test_every_published_score_matches_the_archive(self):
        data = json.loads(OUTPUT.read_text(encoding="utf-8"))
        self.assertEqual(data["sample_size"]["archived_pairs"], 230)
        readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
        for row in data["archived_scores"].values():
            base, new = row["baseline"], row["entroly"]
            expected = (
                f'| {row["budget"]:,} | {base["correct"]}/{row["n"]} | '
                f'{new["correct"]}/{row["n"]} | {base["tokens"]:,} → {new["tokens"]:,} |'
            )
            self.assertIn(expected, readme)
