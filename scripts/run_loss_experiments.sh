#!/bin/bash
# Loss 비교·과적합·ablation 실험을 순차 실행합니다. CPU 경합을 막기 위해 한 번에 하나만 돌립니다.
# 각 실행은 실제448 DEV_ONLY Fixture이며 본 학습(30품목)은 포함하지 않습니다.
set -u
cd ~/gan
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
PREPARED=artifacts/spatial/scn/fixture_448_v2
LOG=reports/spatial/scn/experiment_queue.log
echo "queue start $(date -Is)" >> "$LOG"

run() {
  name="$1"; shift
  echo "=== $name start $(date -Is)" >> "$LOG"
  "$@" >> "$LOG" 2>&1
  code=$?
  echo "=== $name exit=$code $(date -Is)" >> "$LOG"
}

# 1) 단일 제품 과적합 (L0 대조, L1 가중 BCE)
run overfit_l0 uv run python -m hcgan.spatial.scn train --prepared "$PREPARED" --config configs/spatial/diagnostic/overfit_l0.yaml
run overfit_l1 uv run python -m hcgan.spatial.scn train --prepared "$PREPARED" --config configs/spatial/diagnostic/overfit_l1.yaml

# 2) Loss 비교 L0~L5 (동일 데이터/seed/300step/평가 정책)
for cfg in l0_baseline l1_wbce_dice l2_focal_dice l3_wbce_tversky l4_focal_tversky l5_staged; do
  run "loss_$cfg" uv run python -m hcgan.spatial.scn train --prepared "$PREPARED" --config "configs/spatial/diagnostic/$cfg.yaml"
done

echo "queue done $(date -Is)" >> "$LOG"
