"""Synthetic regression tests for the offline five-word scorer."""

import subprocess
import sys
import unittest
from pathlib import Path

from examples.five_word_scorer import score_reply

CORRECT = '{"0":475,"6249":475,"6250":0,"6251":0}'


class FiveWordScorerTests(unittest.TestCase):
    def test_exact_object_scores_four(self):
        self.assertEqual(score_reply(CORRECT), 4)
        self.assertEqual(
            score_reply(' \n {"6251": 0, "6249":475, "0":475, "6250":0} \t'), 4
        )

    def test_wrong_integer_or_type_loses_only_its_point(self):
        for value in ("475", "false", '"0"', "0.0", "null", "[]"):
            with self.subTest(value=value):
                self.assertEqual(
                    score_reply('{"0":475,"6249":475,"6250":' + value + ',"6251":0}'),
                    3,
                )

    def test_malformed_or_wrong_shape_scores_zero(self):
        for reply in (
            "Here is the JSON output: " + CORRECT,
            "```json\n" + CORRECT + "\n```",
            CORRECT + CORRECT,
            '{"0":475,"6249":475,"6250":0}',
            '{"0":475,"6249":475,"6250":0,"6251":0,"extra":0}',
            '{"0":475,"6249":475,"6250":0,"6250":0,"6251":0}',
            '{"0":475,"6249":475,"6250":NaN,"6251":0}',
            '{"0":475,"6249":475,"6250":Infinity,"6251":0}',
            '{"0":475,"6249":475,"6250":0,"6251":}',
            '{"0":475,"6249":475,"6250":0,"6251":0,}',
            "[]",
            "null",
            '"text"',
            "1",
            "",
        ):
            with self.subTest(reply=reply):
                self.assertEqual(score_reply(reply), 0)

    def test_cli_reads_stdin_and_prints_only_score(self):
        script = Path(__file__).resolve().parents[1] / "examples/five_word_scorer.py"
        for reply, expected in ((CORRECT, "4/4\n"), ("not JSON", "0/4\n")):
            with self.subTest(reply=reply):
                completed = subprocess.run(
                    [sys.executable, str(script)],
                    input=reply,
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=10,
                )
                self.assertEqual(completed.stdout, expected)
                self.assertEqual(completed.stderr, "")


if __name__ == "__main__":
    unittest.main()
