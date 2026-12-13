"""Synthetic tests for the privacy-review gate, never runtime input data."""
import hashlib
import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "privacy_audit", Path(__file__).resolve().parents[1] / "scripts" / "audit_privacy_sources.py"
)
audit_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit_module)


class PrivacyReviewGateTest(unittest.TestCase):
    def test_cross_language_and_binary_inventory_and_stale_reviews(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            samples = {
                "sample.py": b"def square(x):\n    return x*x\n",
                "sample.rs": b"fn f() { println!(\"fixture\"); }\n",
                "sample.ts": b"fetch('https://example.invalid');\n",
                "sample.java": b"// FileOutputStream fixture\n",
                "sample.sh": b"echo fixture\n",
                "Dockerfile": b"FROM scratch\n",
                "sample.jar": b"\x00\x01fixture",
            }
            for name, raw in samples.items():
                (root / name).write_bytes(raw)
            subprocess.run(["git", "-C", str(root), "add", "."], check=True)
            report = audit_module.audit(root)
            self.assertEqual(report["total_files"], len(samples))
            self.assertEqual(report["unreviewed_files"], len(samples))
            self.assertFalse(report["review_attestations_complete"])
            self.assertFalse(report["certified_zero_retention"])
            items = {item["path"]: item for item in report["files"]}
            self.assertEqual(items["sample.ts"]["language"], "typescript")
            self.assertEqual(items["sample.jar"]["kind"], "binary")
            self.assertIn("network", items["sample.ts"]["candidate_lines"][0]["categories"])
            self.assertIn("persistence", items["sample.java"]["candidate_lines"][0]["categories"])

            # Only a synthetic fixture gets a synthetic attestation.
            manifest = root / audit_module.MANIFEST
            manifest.parent.mkdir()
            manifest.write_text(json.dumps({
                "schema": "entroly.privacy-review.v1",
                "files": {"sample.py": {
                    "sha256": hashlib.sha256(samples["sample.py"]).hexdigest(),
                    "full_file_reviewed": True,
                    "disposition": "pure_local_computation",
                    "data_flow": "Numeric input squared and returned.",
                    "reviewer": "synthetic test fixture",
                    "candidates": {},
                }},
            }), encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "add", "."], check=True)
            report = audit_module.audit(root)
            self.assertEqual(report["attested_files"], 1)
            self.assertFalse(report["review_attestations_complete"])
            (root / "sample.py").write_text("def square(x):\n    return x*x*x\n", encoding="utf-8")
            self.assertEqual(audit_module.audit(root)["attested_files"], 0)

    def test_candidate_without_disposition_cannot_pass(self):
        item = audit_module.inspect_source("fixture.js", "fetch(url);")
        item["sha256"] = "fixture"
        entry = {
            "sha256": "fixture", "full_file_reviewed": True,
            "disposition": "pure_local_computation", "reviewer": "fixture",
            "data_flow": "fixture", "candidates": {},
        }
        self.assertIn("candidate review coverage mismatch", audit_module._review_errors(item, entry))
        self.assertTrue(audit_module.inspect_source("bad.py", "def broken(")["python_parse_error"])


if __name__ == "__main__":
    unittest.main()
