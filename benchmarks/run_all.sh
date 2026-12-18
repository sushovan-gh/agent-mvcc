#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${REPO_ROOT}/.venv/bin/python"
if [ ! -x "$PYTHON" ]; then
  PYTHON="python3"
fi

"$PYTHON" benchmarks/cross_state_bench.py \
  --agents 2,4,8,16 \
  --seeds 42,43,44 \
  --workflows-per-family 24 \
  --ablation \
  --output-dir benchmarks/results

"$PYTHON" benchmarks/plot_results.py \
  --input benchmarks/results/benchmark_summary.json \
  --out-dir paper/figures

echo "Done: results in benchmarks/results/ and figures in paper/figures/"
