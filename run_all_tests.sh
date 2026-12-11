#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-}
if [[ "$mode" != "" && "$mode" != "--cuda" ]] || [[ $# -gt 1 ]]; then
  echo 'Usage: bash run_all_tests.sh [--cuda]' >&2; exit 2
fi
PYTHON=${PYTHON:-python}
"$PYTHON" scripts/import_references.py --verify-only
cmake -S . -B build -DUSE_CUDA=OFF -DREQUIRE_COURSE_REFERENCE=ON -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure --no-tests=error
if [[ "$mode" == "--cuda" ]]; then
  command -v nvidia-smi >/dev/null && nvidia-smi -L || { echo 'BLOCKED: no visible NVIDIA GPU'; exit 1; }
  cmake -S . -B build-cuda -DUSE_CUDA=ON -DREQUIRE_COURSE_REFERENCE=ON -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
  cmake --build build-cuda --config Release
  ctest --test-dir build-cuda -C Release --output-on-failure --no-tests=error
fi
