"""Change only the hosted API image; never deploy directly from CI."""
import argparse
import re
from pathlib import Path

import yaml

parser = argparse.ArgumentParser()
parser.add_argument("--project", required=True)
parser.add_argument("--region", default="us-central1")
parser.add_argument("--digest", required=True)
args = parser.parse_args()
if not re.fullmatch(r"sha256:[0-9a-f]{64}", args.digest):
    parser.error("expected an immutable sha256 digest")
if not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", args.project):
    parser.error("invalid GCP project ID")
if not re.fullmatch(r"[a-z]+-[a-z]+[0-9]+", args.region):
    parser.error("invalid GCP region")
target = Path(__file__).resolve().parents[1] / "environments/gke.yaml"
values = yaml.safe_load(target.read_text())
if values.get("projectId") != args.project or values.get("domain", "").startswith("REPLACE_"):
    parser.error("configure the project and domain before promoting an image")
values["image"] = {"repository": f"{args.region}-docker.pkg.dev/{args.project}/entroly/hosted-api", "digest": args.digest}
target.write_text(yaml.safe_dump(values, sort_keys=False))
