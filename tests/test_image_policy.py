import json

import pytest

from scripts.image_policy import assess


def test_promotion_requires_both_os_and_language_evidence():
    for results in [[], [{"Type": "python-pkg"}], [{"Class": "os-pkgs"}]]:
        with pytest.raises(ValueError):
            assess({"Results": results})


def test_promotion_keeps_unfixed_findings_visible_but_blocks_secrets_and_fixes():
    result = assess({"Results": [
        {"Class": "os-pkgs", "Vulnerabilities": [
            {"Severity": severity, "FixedVersion": fixed, "VulnerabilityID": str(i),
             "PkgName": "example", "InstalledVersion": "1"}
            for i, (severity, fixed) in enumerate([
                ("CRITICAL", ""), ("HIGH", "2"), ("HIGH", ""), ("MEDIUM", "2"),
            ])
        ]},
        {"Type": "python-pkg", "Secrets": [{"RuleID": "demo", "Match": "sensitive value"}]},
        {"Misconfigurations": [{"ID": "DS-0002", "Severity": "HIGH"}]},
    ]})
    assert len(result["findings"]) == 6
    assert result["blocked"] == 4
    assert "sensitive value" not in json.dumps(result)
    assert "demo" not in json.dumps(result)
    assert {"kind": "credential_match", "blocking": True} in result["findings"]
