#!/usr/bin/env bash
# Stage optimized + baseline period_search sources, build a Linux Docker image,
# and run the benchmark for both. Requires Docker and rsync.
#
# Usage: ./docker/linux/run.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CTX="$(mktemp -d "${TMPDIR:-/tmp}/ps_linux_bench.XXXXXX")"
trap 'rm -rf "$CTX"' EXIT

mkdir -p "$CTX/optimized" "$CTX/baseline"

# Optimized: current working tree (exclude build artifacts and bulky test data).
rsync -a --exclude='*.o' --exclude='period_search_BOINC' \
      --exclude='input_period_search' \
      "$REPO_ROOT/period_search/" "$CTX/optimized/"

# Baseline: original sources from git main, plus the standalone shim/build files.
git -C "$REPO_ROOT" archive main period_search | tar -x -C "$CTX/baseline" --strip-components=1
cp -R "$REPO_ROOT/period_search/boinc_compat" "$CTX/baseline/"
cp "$REPO_ROOT/period_search/Makefile_linux" "$REPO_ROOT/period_search/benchmark.sh" "$CTX/baseline/"

cp "$REPO_ROOT/docker/linux/Dockerfile" "$CTX/Dockerfile"

docker build -t ps-linux-bench "$CTX"
docker run --rm ps-linux-bench
