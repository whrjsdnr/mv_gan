# MV-SCN 단계별 진단 명령

현재 전체30품목 본 학습 명령은 보류합니다. ROI 후보가 실제 GT를 크게 제외하고 있으며,
단일 표본 과적합 성공은 일반화/정상 제품 위치 생성 성공이 아닙니다.
기존 명령 문서는 로컬 `artifacts/spatial/scn/rootcause_commands_before_revision.md`로 보존했습니다.

프로젝트 루트에서 기존 Python3.12/CPU-only 환경을 사용합니다.

```bash
cd ~/gan
export UV_CACHE_DIR="$PWD/.uv-cache"
mkdir -p .cache/tmp
export TMPDIR="$PWD/.cache/tmp"
uv sync --locked
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

다른 학습·진단 프로세스와 동시에 CPU 성능을 비교하지 마세요.
아래 출력 폴더는 새 이름이어야 합니다. 기존 폴더를 삭제할 필요가 없습니다.

```bash
# 실제 Fixture의 RGB/mask/ROI/좌표 정합과 UNKNOWN 검사
uv run python -m hcgan.spatial.scn.rootcause alignment --threads 2 --output artifacts/spatial/scn/alignment_next

# E0~E3 실제 checkpoint: 원시 logit/확률·임계값 sweep·5시점 패널
uv run python -m hcgan.spatial.scn.rootcause checkpoints --threads 2 --output artifacts/spatial/scn/checkpoints_next
# 원하는 checkpoint만 선택
uv run python -m hcgan.spatial.scn.rootcause checkpoints --experiments E3 --threads 2 --output artifacts/spatial/scn/checkpoint_E3_next

# 같은 실제 Train 제품의 CPU 시간 분해, thread2/4/6, checkpointing, deep supervision 비교
uv run python -m hcgan.spatial.scn.rootcause profile --output artifacts/spatial/scn/profile_next

# D0: 실제 PCB 불량 한 이미지,448px, 최대600step/600초, 기준 달성 시 조기 종료
# pos_weight는 실행 시 실제 Train 유효 픽셀에서 다시 계산합니다.
uv run python -m hcgan.spatial.scn.rootcause overfit --config configs/spatial/diagnostic/d0_rootcause.yaml --output artifacts/spatial/scn/D0_next

# 기존 검증된 D0 checkpoint에서 추가1step 재개 (새 결과 경로)
uv run python -m hcgan.spatial.scn.rootcause overfit --resume artifacts/spatial/scn/rootcause_D0_v1/checkpoint.pt --steps 111 --seconds 60 --threads 2 --output artifacts/spatial/scn/D0_resume_next

# D0 통과 보고서를 요구하고 D1~D6를 단계별로 검사합니다.
# 각 단계 최대300step/480초, 실패하면 뒤 단계는 실행하지 않습니다.
uv run python -m hcgan.spatial.scn.incremental --d0-report artifacts/spatial/scn/D0_next/overfit_private.json --output artifacts/spatial/scn/incremental_next --threads 2 --steps 300 --seconds 480

# 전체 회귀 검사와 코드 검사
uv run pytest --basetemp=.cache/pytest-user-diagnostics -q
uv run ruff check .
```

모든 과적합 결과는 실제 관측 RGB의 디버그 결과입니다. 기존 Generator/Discriminator는 변경하지 않습니다.
공통 benchmark 승인·ROI 독립 검수·Train-only prior 재구축·최소 모델 게이트·누출 없는 내부검증을
확인한 다음 전체 학습 설정을 검토해야 합니다. 현재 GPU8GB 적합성/시간은 검증하지 않았습니다.

---

## Stage 1 RGB 공간 특징 사전학습 (2026-11-30, 별도 작업 라인)

Heatmap·조건 입력이 구조적으로 없는 RGB 사전학습입니다(`stage1.py`, `Stage1MVSCN`).
3단계(Stage1 RGB 사전학습 → Stage2 `conditional.py` 조걸부 생성 → Stage3 팀 GAN)를 분리하며,
공통 계약은 변경하지 않습니다. prior 없이 실행합니다(`with_prior=False`). 보고서는
`reports/spatial/scn/SPATIAL_PRETRAINING_ARCHITECTURE.md` 등 Stage 1 문서를 참조하세요.

### 학습 (P0~P6)

```bash
uv run python -m hcgan.spatial.scn stage1-train \
  --prepared artifacts/spatial/scn/fixture_448_v2 \
  --config configs/spatial/stage1/p0_encoder_decoder.yaml
```

config: `p0_encoder_decoder`/`p1_view_embedding`/`p2_cross_view_fusion`/`p3_highres_skip`/
`p4_roi_head`/`p5_masked_recon`/`p6_contrastive`(configs/spatial/stage1/). 게이트:
`gate_single_image`(단일 불량 이미지)·`gate_single_product`(단일 제품 5시점).
checkpoint는 stage=1 지문으로 관측 MVSCN과 구분합니다.

### RGB 외형 의존성 감사 (8종 입력)

```bash
uv run python -m hcgan.spatial.scn rgb-audit \
  --prepared artifacts/spatial/scn/fixture_448_v2 \
  --checkpoint runs/spatial/stage1_p2_cross_view_fusion/checkpoint.pt \
  --split internal_validation --output artifacts/spatial/scn/rgb_audit/stage1_p2
```

Original/Zero/Mean/Spatial Shuffle/Product Shuffle/Cross Category/Gaussian Blur/View Shuffle을
같은 checkpoint·데이터·threshold(0.5)로 비교합니다. Stage 1과 관측 MVSCN을 모두 지원합니다.

### CPU 구간별 계측

```python
from hcgan.spatial.scn.training import profile_step_breakdown
profile_step_breakdown("configs/spatial/diagnostic/l1_wbce_dice.yaml",
                       "artifacts/spatial/scn/fixture_448_v2", steps=5,
                       destination="artifacts/spatial/scn/cpu_profile/breakdown.json")
```

### 데이터 규모별 subset

`artifacts/spatial/scn/scaling/train_{100,300,1000}.json`(품목×상태 층화 중첩)과
`validation_60.json`(고정 평가 집합)을 config의 `train_subset`/`eval_subset`로 지정합니다.

```bash
uv run python -m hcgan.spatial.scn stage1-train \
  --prepared artifacts/spatial/scn/common30k_train_448 \
  --config configs/spatial/stage1/p2_cross_view_fusion.yaml \
  --run runs/spatial/stage1_scale_100
```

전체 4,200제품은 사용자가 실행합니다(Stage 1은 build-priors 불필요).

이번 최종검증은pytest151개통과입니다. 전체Ruff에는이번에수정하지않은Notebook36건과별도작업중인시험1건이남아있습니다.
D5는126step TIME_LIMIT/최종IoU0.656058로미통과하여D6를실행하지않았습니다.
