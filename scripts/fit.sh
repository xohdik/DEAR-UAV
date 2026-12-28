#!/usr/bin/env bash
# Run from repository root with the training environment active.
set -euo pipefail
size="${1:-960}"
if [[ "$size" != 96 && "$size" != 960 ]]; then
    echo "Usage: bash scripts/fit.sh [96|960]" >&2
    exit 2
fi
export USE_TF=0 YOLO_AUTOINSTALL=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs
for seed in 42 123 456; do
    python -u -m dear_uav.train --size "$size" --seed "$seed" 2>&1 | tee -a "logs/train_${size}_${seed}.log"
done
