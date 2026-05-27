#!/usr/bin/env bash
#
# Run the FWIK + edge-collision experiment grid sequentially.
#
# Usage:
#   bash FutureWindow_test/scripts/run_fwik_edge_collision_grid.sh
#   bash FutureWindow_test/scripts/run_fwik_edge_collision_grid.sh num_sample:=5 num_points:=10
#
# Optional environment override:
#   OUTPUT_ROOT=/tmp/fwik_grid bash FutureWindow_test/scripts/run_fwik_edge_collision_grid.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PACKAGE_DIR}/csv_dir/FWIK_edge_collision_grid_${TIMESTAMP}}"

mkdir -p "${OUTPUT_ROOT}"

echo "FWIK edge-collision grid output root: ${OUTPUT_ROOT}"

for window_size in 1 2 3 4 5; do
  for ((col_win_size = 1; col_win_size <= window_size; col_win_size++)); do
    run_dir="${OUTPUT_ROOT}/ws${window_size}_col${col_win_size}"
    mkdir -p "${run_dir}"

    echo
    echo "Running FWIK edge-collision experiment: window_size=${window_size}, col_win_size=${col_win_size}"
    echo "Output directory: ${run_dir}"

    ros2 launch future_window_pipeline future_window_pipeline.launch.py \
      method:=fwik \
      edge_collision:=true \
      window_size:="${window_size}" \
      col_win_size:="${col_win_size}" \
      output_dir:="${run_dir}" \
      "$@"
  done
done

echo
echo "FWIK edge-collision grid finished: ${OUTPUT_ROOT}"
