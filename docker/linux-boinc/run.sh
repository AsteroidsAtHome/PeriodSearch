#!/usr/bin/env bash
# Build period_search_BOINC for Linux linked against the REAL BOINC libraries
# (libboinc-app-dev) inside Docker, then run a correctness check + benchmark.
# Requires Docker and rsync.
#
# Usage: ./docker/linux-boinc/run.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CTX="$(mktemp -d "${TMPDIR:-/tmp}/ps_linux_boinc.XXXXXX")"
trap 'rm -rf "$CTX"' EXIT

mkdir -p "$CTX/period_search"
rsync -a --exclude='*.o' --exclude='period_search_BOINC' \
      --exclude='input_period_search' \
      "$REPO_ROOT/period_search/" "$CTX/period_search/"
cp "$REPO_ROOT/docker/linux-boinc/Dockerfile" "$CTX/Dockerfile"

docker build -t ps-linux-boinc "$CTX"
docker run --rm ps-linux-boinc
