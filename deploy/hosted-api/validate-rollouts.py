"""Validate application CRs against schemas from the pinned controller chart."""
import argparse
import copy
from pathlib import Path

import jsonschema
import yaml

parser = argparse.ArgumentParser()
parser.add_argument("controller_manifest")
parser.add_argument("application_manifest", nargs="+")
parser.add_argument("--kinds", nargs="+", default=["Rollout", "AnalysisTemplate"])
parser.add_argument("--expected", type=int, default=2)
args = parser.parse_args()
crds = list(yaml.safe_load_all(Path(args.controller_manifest).read_text(encoding="utf-8-sig")))
schemas = {}
for crd in crds:
    if crd and crd.get("kind") == "CustomResourceDefinition":
        for version in crd["spec"]["versions"]:
            schemas[(crd["spec"]["names"]["kind"], version["name"])] = version["schema"]["openAPIV3Schema"]

def strict(schema):
    if isinstance(schema, dict):
        if "properties" in schema and not schema.get("x-kubernetes-preserve-unknown-fields"):
            schema.setdefault("additionalProperties", False)
        for value in schema.values():
            strict(value)
    elif isinstance(schema, list):
        for value in schema:
            strict(value)

checked = 0
for manifest in args.application_manifest:
    for resource in yaml.safe_load_all(Path(manifest).read_text(encoding="utf-8-sig")):
        if resource and resource.get("kind") in args.kinds:
            schema = copy.deepcopy(schemas[(resource["kind"], resource["apiVersion"].split("/")[1])])
            strict(schema)
            jsonschema.validate(resource, schema)
            checked += 1
assert checked == args.expected, "unexpected number of validated custom resources"
print(f"Pinned controller CRD schemas passed: {checked} resources")
