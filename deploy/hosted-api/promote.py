"""Change only the hosted API image; never deploy directly from CI."""
import argparse
import re
from pathlib import Path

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
target = Path(__file__).resolve().parents[1] / "kubernetes/production/kustomization.yaml"
text = target.read_text()
text, names = re.subn(r"    newName: .*", f"    newName: {args.region}-docker.pkg.dev/{args.project}/entroly/hosted-api", text)
text, digests = re.subn(r"    (?:newTag|digest): .*", f"    digest: {args.digest}", text)
if names != 1 or digests != 1:
    parser.error("unexpected image configuration; refusing to edit")
target.write_text(text)
