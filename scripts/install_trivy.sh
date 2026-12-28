#!/usr/bin/env bash
# Linux x64 hosted runners. Verify before extracting any executable.
set -euo pipefail
cd "$(mktemp -d)"
curl --fail --silent --show-error --location --retry 3 --proto '=https' \
  https://github.com/aquasecurity/trivy/releases/download/v0.77.0/trivy_0.77.0_Linux-64bit.tar.gz -o trivy.tgz
echo 'c9504e6ff8184b91e8e7266c84ad8538f76347f1e5488e07cb083855883cd9a6  trivy.tgz' | sha256sum --check -
tar -xzf trivy.tgz trivy
echo "$PWD" >> "$GITHUB_PATH"
