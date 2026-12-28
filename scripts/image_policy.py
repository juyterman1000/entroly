"""Reduce Trivy JSON to non-sensitive evidence and a promotion decision."""
import json
import sys
from pathlib import Path


def assess(report):
    results = report["Results"]
    if not any(r.get("Class") == "os-pkgs" for r in results):
        raise ValueError("No OS scan evidence")
    if not any(r.get("Type") == "python-pkg" for r in results):
        raise ValueError("No Python scan evidence")
    findings = []
    blocked = 0
    for result in results:
        for item in result.get("Vulnerabilities") or []:
            level = item["Severity"]
            fixed = item.get("FixedVersion", "")
            deny = level == "CRITICAL" or (level == "HIGH" and bool(fixed))
            blocked += int(deny)
            findings.append({
                "id": item["VulnerabilityID"], "severity": level, "package": item["PkgName"],
                "installed": item["InstalledVersion"], "fixed": fixed, "blocking": deny,
            })
        for item in result.get("Misconfigurations") or []:
            deny = item["Severity"] in {"HIGH", "CRITICAL"}
            findings.append({"id": item["ID"], "severity": item["Severity"], "blocking": deny})
            blocked += int(deny)
        # Only retain a count and a fixed label. Even scanner metadata
        # must never copy arbitrary strings from a matched credential.
        for _ in range(len(result.get("Secrets") or [])):
            findings.append({"kind": "credential_match", "blocking": True})
            blocked += 1
    return {"blocked": blocked, "findings": findings}


if __name__ == "__main__":
    evidence = assess(json.loads(Path(sys.argv[1]).read_text()))
    Path(sys.argv[2]).write_text(json.dumps(evidence, indent=2))
    print(f"{len(evidence['findings'])} findings, {evidence['blocked']} blocking")
    sys.exit(int(bool(evidence["blocked"])))
