#!/bin/bash
# Stage 1 데이터 규모별 실험(100/300/1000)을 순차 실행합니다. P3, pos_weight=공통30K 실측.
set -u
cd ~/gan
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
PREPARED=artifacts/spatial/scn/common30k_train_448
LOG=reports/spatial/scn/stage1_scaling.log
echo "scaling queue start $(date -Is)" >> "$LOG"
for n in 100 300 1000; do
  echo "=== scale_$n start $(date -Is)" >> "$LOG"
  uv run python -m hcgan.spatial.scn stage1-train --prepared "$PREPARED" --config "configs/spatial/stage1/scale_$n.yaml" >> "$LOG" 2>&1
  echo "=== scale_$n exit=$? $(date -Is)" >> "$LOG"
done
echo "scaling queue done $(date -Is)" >> "$LOG"
