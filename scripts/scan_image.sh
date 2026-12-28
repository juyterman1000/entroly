#!/usr/bin/env bash
# Scan each platform from one immutable input. Never upload raw secret reports.
set -euo pipefail
source_image=${1:?expected OCI archive or registry image}
reports="${RUNNER_TEMP:?}/image-evidence"
mkdir -p "$reports"
if ! command -v skopeo >/dev/null; then
  sudo apt-get update
  sudo apt-get install -y --no-install-recommends skopeo
fi
skopeo inspect --raw "$source_image" > "$reports/index.json"
digest="sha256:$(sha256sum "$reports/index.json" | cut -d' ' -f1)"
echo "digest=$digest" >> "$GITHUB_OUTPUT"
if [[ "$source_image" == docker://* ]]; then
  source_image="${source_image%:*}@$digest"
fi
verdict=0
for arch in amd64 arm64; do
  jq -e --arg arch "$arch" '[.manifests[] | select(.platform.os == "linux" and .platform.architecture == $arch)] | length == 1' "$reports/index.json" >/dev/null
  tarfile="$RUNNER_TEMP/$arch.tar"
  skopeo --override-os linux --override-arch "$arch" copy "$source_image" "docker-archive:$tarfile"
  config=$(tar -xOf "$tarfile" manifest.json | jq -er '.[0].Config')
  tar -xOf "$tarfile" -- "$config" | jq -e --arg arch "$arch" '
    .architecture == $arch and .os == "linux" and .config.User == "10001:10001"
  ' >/dev/null || verdict=1
  trivy image --input "$tarfile" --scanners vuln,secret --image-config-scanners secret,misconfig \
    --format json --output "$RUNNER_TEMP/$arch.json"
  python scripts/image_policy.py "$RUNNER_TEMP/$arch.json" "$reports/$arch.json" || verdict=1
  trivy image --input "$tarfile" --format cyclonedx --output "$reports/$arch.cdx.json"
  rm -f "$tarfile" "$RUNNER_TEMP/$arch.json"
done
exit "$verdict"
