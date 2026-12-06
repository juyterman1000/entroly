"""Check rendered production contracts; --template allows unconfigured examples."""
import argparse
import re
from pathlib import Path

import yaml

parser = argparse.ArgumentParser()
parser.add_argument("manifest")
parser.add_argument("--template", action="store_true")
parser.add_argument("--platform", choices=("gke", "k3s"), default="gke")
args = parser.parse_args()
text = Path(args.manifest).read_text(encoding="utf-8-sig")
docs = [d for d in yaml.safe_load_all(text) if d]
def resource(kind):
    matches = [d for d in docs if d["kind"] == kind]
    assert len(matches) == 1, f"expected exactly one {kind}"
    return matches[0]

deployment = resource("Rollout")["spec"]
assert "replicas" not in deployment, "HPA must own replica count without GitOps resets"
blue_green = deployment["strategy"]["blueGreen"]
assert blue_green["prePromotionAnalysis"] and blue_green["postPromotionAnalysis"]
assert blue_green["scaleDownDelaySeconds"] >= 360
pod = deployment["template"]["spec"]
assert pod["automountServiceAccountToken"] is False
assert pod["securityContext"]["runAsNonRoot"] is True
if args.platform == "gke":
    assert any(c["topologyKey"] == "topology.kubernetes.io/zone" and c.get("minDomains", 0) >= 2 for c in pod["topologySpreadConstraints"])
container = pod["containers"][0]
assert container["securityContext"]["readOnlyRootFilesystem"] is True
for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
    assert container[probe]["httpGet"]["path"] in ("/readyz", "/livez")
assert resource("HorizontalPodAutoscaler")["spec"]["maxReplicas"] <= 4
assert resource("HorizontalPodAutoscaler")["spec"]["minReplicas"] >= (2 if args.platform == "gke" else 1)
assert resource("HorizontalPodAutoscaler")["spec"]["scaleTargetRef"]["kind"] == "Rollout"
assert resource("PodDisruptionBudget")["spec"]["minAvailable"] >= 1
policy = next(d for d in docs if d["kind"] == "NetworkPolicy" and d["metadata"]["name"] == "entroly-api")
assert {p["port"] for rule in policy["spec"]["egress"] for p in rule["ports"]} == {53, 4318}
analysis = resource("AnalysisTemplate")["spec"]["metrics"][0]
assert analysis["failureLimit"] == 0
assert analysis["provider"]["job"]["spec"]["backoffLimit"] == 0
assert analysis["provider"]["job"]["spec"]["activeDeadlineSeconds"] <= 180
paths = resource("Ingress")["spec"]["rules"][0]["http"]["paths"]
assert {p["path"] for p in paths} == {"/v1/optimize", "/readyz"}
assert all(p["pathType"] == "Exact" for p in paths)
if args.platform == "gke":
    assert resource("PodMonitoring")["spec"]["endpoints"][0]["path"] == "/metrics"
    assert resource("SecretStore")["apiVersion"] == "external-secrets.io/v1"
    assert len([d for d in docs if d["kind"] == "ExternalSecret"]) == 2
else:
    assert resource("Ingress")["metadata"]["annotations"]["traefik.ingress.kubernetes.io/router.entrypoints"] == "websecure"
    assert resource("Ingress")["spec"]["tls"][0]["secretName"]
if not args.template:
    assert "REPLACE_" not in text and "not-promoted" not in text, "configure project and domain first"
    assert re.search(r"@sha256:[0-9a-f]{64}$", container["image"]), "immutable digest required"
    assert not container["image"].endswith("0" * 64), "promote a real image digest"
print("Production manifest contracts passed" + (" (template only; not launch-ready)" if args.template else ""))
