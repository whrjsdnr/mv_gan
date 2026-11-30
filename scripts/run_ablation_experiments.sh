#!/bin/bash
# 아키텍처 ablation을 순차 실행합니다. 손실은 L1(Weighted BCE+Dice)로 고정, 448/5시점 유지.
set -u
cd ~/gan
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
PREPARED=artifacts/spatial/scn/fixture_448_v2
LOG=reports/spatial/scn/ablation_queue.log
echo "ablation queue start $(date -Is)" >> "$LOG"
for cfg in a0_reference a1_base16 a2_highres_skip a3_defect_branch a4_deep_supervision a5_no_fusion a6_no_heat; do
  echo "=== $cfg start $(date -Is)" >> "$LOG"
  uv run python -m hcgan.spatial.scn train --prepared "$PREPARED" --config "configs/spatial/diagnostic/$cfg.yaml" >> "$LOG" 2>&1
  echo "=== $cfg exit=$? $(date -Is)" >> "$LOG"
done
echo "ablation queue done $(date -Is)" >> "$LOG"
