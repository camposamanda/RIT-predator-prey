#!/usr/bin/env bash
set -euo pipefail

# Replace THRESHOLD_1 and THRESHOLD_2 with the two values from your paper
THRESHOLD_1=0.001
THRESHOLD_2=0.000001

echo "Running simulation 1: collapse_threshold=${THRESHOLD_1}"
python3 generate_data_heatmap.py --collapse-threshold "${THRESHOLD_1}"

echo "Running simulation 2: collapse_threshold=${THRESHOLD_2}"
python3 generate_data_heatmap.py --collapse-threshold "${THRESHOLD_2}"

echo "Both simulations completed successfully."
