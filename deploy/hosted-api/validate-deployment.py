"""Check rendered production contracts; --template allows unconfigured examples."""
import argparse
import re
from pathlib import Path

import yaml

parser = argparse.ArgumentParser()
parser.add_argument("manifest")
parser.add_argument("--template", action="store_true")
args = parser.parse_args()
text = Path(args.manifest).read_text(encoding="utf-8-sig")
docs = list(yaml.safe_load_all(text))
def resource(kind):
    matches = [d for d in docs if d["kind"] == kind]
    assert len(matches) == 1, f"expected exactly one {kind}"
    return matches[0]

deployment = resource("Deployment")["spec"]
assert "replicas" not in deployment, "HPA must own replica count without GitOps resets"
assert deployment["strategy"]["rollingUpdate"]["maxUnavailable"] == 0
pod = deployment["template"]["spec"]
assert pod["automountServiceAccountToken"] is False
assert pod["securityContext"]["runAsNonRoot"] is True
assert any(c["topologyKey"] == "topology.kubernetes.io/zone" and c.get("minDomains", 0) >= 2 for c in pod["topologySpreadConstraints"])
container = pod["containers"][0]
assert container["securityContext"]["readOnlyRootFilesystem"] is True
for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
    assert container[probe]["httpGet"]["path"] in ("/readyz", "/livez")
assert resource("HorizontalPodAutoscaler")["spec"]["maxReplicas"] <= 4
assert resource("HorizontalPodAutoscaler")["spec"]["minReplicas"] >= 2
assert resource("PodDisruptionBudget")["spec"]["minAvailable"] >= 1
assert resource("NetworkPolicy")["spec"]["egress"] == []
paths = resource("Ingress")["spec"]["rules"][0]["http"]["paths"]
assert {p["path"] for p in paths} == {"/v1/optimize", "/readyz"}
assert all(p["pathType"] == "Exact" for p in paths)
assert resource("PodMonitoring")["spec"]["endpoints"][0]["path"] == "/metrics"
if not args.template:
    assert "REPLACE_" not in text and "not-promoted" not in text, "configure project and domain first"
    assert re.search(r"@sha256:[0-9a-f]{64}$", container["image"]), "immutable digest required"
print("Production manifest contracts passed" + (" (template only; not launch-ready)" if args.template else ""))
