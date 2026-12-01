# Stage1 정규화와 검증 기반 종료 (2026-12-01)

Stage1은 GAN 자체가 아니라 RGB 공간 특징 모델입니다. 담당 밖 Generator/Discriminator는 수정하지 않았습니다. Heatmap/조건 입력과 448px·5시점 계약은 그대로입니다.

`model.dropout`은 bottleneck 공간 특징에 적용하는 Dropout2d이며 기본 0입니다. 평가 시 해제되고 checkpoint에 새 파라미터를 추가하지 않습니다. `weight_decay`는 기존 AdamW 설정을 재사용합니다. 생략 시 기존 0.01을 보존하고 새 regularized 설정에서만 0.0001을 명시합니다.

`validation_interval`은 optimizer step 기준이며 기본 500입니다(기존 `eval_interval`이 있으면 호환하여 사용). `checkpoint_best`, 명시적 validation_interval, 또는 patience를 켠 경우 주기 검증합니다. 기존 옵션을 모두 생략하면 추가 검증을 강제하지 않습니다. 검증은 review의 `Sweep`을 재사용하고 `validation.jsonl` 및 stdout에 AUPRC, IoU/Dice@0.5, 최적 threshold와 IoU/Dice를 함께 기록합니다. 최적 threshold는 해당 내부 Validation에서 선택한 진단값이며 Test 성능이 아닙니다.

best 선정은 AUPRC 기준입니다. `early_stopping_patience=0`은 비활성, 양수는 연속 미개선 검증 횟수입니다. 기본 min_delta=0이며 선택적으로 조정 가능합니다. 조기종료 상태는 checkpoint의 optional `early_stopping` 필드로 저장·복구합니다. 종료 이유는 `EARLY_STOP`입니다. 기존 checkpoint에 이 필드가 없으면 새로 시작합니다.

## 실행

기존 run을 덮지 않도록 아래 이름이 없는지 확인하세요. 두 비교 실험은 아직 실행하지 않았습니다. CPU에서 직렬 실행하고 동일한 Train100/Validation60을 유지합니다. 100epoch/10000step/4시간은 안전 상한이며 patience가 실제 종료를 결정합니다. (b)는 기존 20epoch를 보장하는 실행이 아닙니다.

```bash
cd ~/gan
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# (a) weight_decay=1e-4, dropout=.1, patience=4
uv run --offline python -m hcgan.spatial.scn stage1-train --prepared artifacts/spatial/scn/common30k_train_448 --config configs/spatial/regularization_v1/regularized.yaml
# (b) 기존 모델과 정규화 설정 + AUPRC 조기종료만
uv run --offline python -m hcgan.spatial.scn stage1-train --prepared artifacts/spatial/scn/common30k_train_448 --config configs/spatial/regularization_v1/early_only.yaml

# 기존 진단을 건너뛰고 빠진 checkpoint만 평가합니다.
uv run --offline python -m hcgan.spatial.scn.stage1_review checkpoints --checkpoint runs/spatial/stage1_p3_stable_train100_ep20_v1 --skip-existing --output artifacts/spatial/scn/p3_stable_ep20_review_v1
# 새 결과 폴더에서 best를 평가합니다.
uv run --offline python -m hcgan.spatial.scn.stage1_review one-checkpoint --checkpoint runs/spatial/stage1_regularized_v1/checkpoint_best.pt --output artifacts/spatial/scn/regularized_best_review_v1
```

`--force`는 지정한 진단 출력 디렉터리를 삭제 후 재작성합니다. 기존 연구 결과에는 사용하지 마세요. symlink·프로젝트 루트·프로젝트 외부 경로는 거부합니다. `--skip-existing`과 함께 사용할 수 없습니다. 플래그 없는 재실행은 `refusing to overwrite existing diagnostics: <path>; use --force`로 거부합니다. `checkpoints`에 명시적으로 run 폴더를 주면 그 안의 interval/best/final을 대상으로 합니다. 기존 결과만 있는 폴더는 source_checkpoint를 통해 원본 run을 찾습니다.

목표는 독립 Validation AUPRC 유지 및 Val/Train AP 비율 10% 이상입니다. best 저장과 조기종료는 암기를 줄이는 실행 장치이며 이 목표 달성을 보장하지 않습니다. 최종 판정은 동일 AP 집계 방식의 Train/Validation 리뷰로 수행하세요.
