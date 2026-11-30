#!/bin/bash
# Stage 1 게이트(§9-3/9-4)와 P0~P3 아키텍처 비교를 순차 실행합니다.
set -u
cd ~/gan
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
PREPARED=artifacts/spatial/scn/fixture_448_v2
LOG=reports/spatial/scn/stage1_queue.log
echo "stage1 queue start $(date -Is)" >> "$LOG"
run() {
  name="$1"; cfg="$2"
  echo "=== $name start $(date -Is)" >> "$LOG"
  uv run python -m hcgan.spatial.scn stage1-train --prepared "$PREPARED" --config "$cfg" >> "$LOG" 2>&1
  echo "=== $name exit=$? $(date -Is)" >> "$LOG"
}
run gate_single_image configs/spatial/stage1/gate_single_image.yaml
run gate_single_product configs/spatial/stage1/gate_single_product.yaml
for cfg in p0_encoder_decoder p1_view_embedding p2_cross_view_fusion p3_highres_skip; do
  run "$cfg" "configs/spatial/stage1/$cfg.yaml"
done
echo "stage1 queue done $(date -Is)" >> "$LOG"
