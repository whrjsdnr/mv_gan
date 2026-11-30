# mv_gan

# HCGAN — Heatmap-Conditioned Defect GAN

산업용 Real-IAD 불량 위치·형태 조건 GAN 연구 프로젝트입니다. HCGAN은 내부 개발명입니다.
기존 `~/MV`, `~/MV/dataset`, `~/agent`를 변경하지 않습니다. 원본 영상은 참조하고 지연 로딩합니다.
현재 본 학습 상태는 **BLOCKED_BY_MANIFEST**입니다. CPU DEV_ONLY 실험과 최종 벤치마크를 구분합니다.
최신 실제 수치와 미완료 항목은 [최종 준비 보고서](reports/FINAL_TRAINING_READINESS.md)를 확인하세요.

Python 3.12와 uv를 사용합니다. `uv sync --locked`는 pyproject의 공식 CPU wheel index에서
CPU 전용 torch/torchvision을 설치합니다. CUDA 패키지를 로컬에 설치하지 않습니다.

```bash
cd ~/gan
uv sync --locked
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
uv run hcgan doctor
uv run hcgan discover-assets --root ~/MV
uv run hcgan audit-data --data-root ~/MV/dataset
uv run hcgan prepare-data
uv run hcgan build-heatmaps
uv run hcgan analyze-morphology
uv run hcgan validate-data
uv run hcgan preview-sampling --category toothbrush --view C1
uv run hcgan smoke-test --device cpu --run runs/new_smoke
uv run hcgan train --config configs/cpu_tiny.yaml --run runs/new_tiny
```

기존 히트맵은 `~/MV/outputs/windows_preserved_20261111_v1`에 있습니다.
`occupancy_known/positive.npy`는 기존 정의에서 빈도입니다. 신규 HCGAN 배열은 관측 횟수와
확률을 별도로 저장합니다. PNG 색을 수치로 역변환하지 않습니다. 상세 출처는
[히트맵 감사](reports/HEATMAP_SOURCE_AUDIT.md), [자산 목록](reports/existing_asset_inventory.csv)을 보세요.

현재 공통 30K 매니페스트가 없어 기존 Train의 toothbrush/C1만 DEV_ONLY로 연결합니다.
제품별 해시로 내부 검증을 분리하며 원본 Validation/Test는 학습하지 않습니다.
공통 데이터 제공 후 다음 어댑터를 사용합니다. master CSV는 image_path, mask_path,
product_id, category, view, status, defect_type, split 열을 포함해야 합니다.
경로는 data-root 기준 상대 경로이고 마스크 누락은 빈 문자열입니다. 30K 크기·제품·시점·분할
계약을 검사하고, 기존 클래스 ID 및 소스 SHA256을 보존합니다. 다른 스키마는 명시적 변환이 필요합니다.

```bash
uv run hcgan prepare-data --common-manifest /path/to/master_manifest.csv --taxonomy /path/to/classes_141.json
# 기존 DEV_ONLY 실행을 보존한 뒤 히트맵·형태·패치 매니페스트를 다시 준비합니다.
```

미등록 제품의 물리 표면이 ROI 정규화로 정렬된다고 가정하지 않습니다. 자동 ROI는
검수 후보이고 배경 및 허용 영역 검사는 마스크 전체에 적용합니다. 정상/불량 제품은
비대응 데이터입니다. 실제 불량은 adversarial/pooled texture/feature reference로만 사용하며,
서로 다른 제품 간 pixel L1을 정답 손실로 사용하지 않습니다.

[아키텍처 및 데이터 흐름](ARCHITECTURE.md)은 Mermaid를 포함합니다. 경량 U-Net, 조건
Embedding, Heatmap Encoder, 선택적 Decoder Fusion/SPADE, Residual/Alpha, 저해상도 Attention,
Conditional Local PatchGAN과 선택적 Global Discriminator를 제공합니다.
손실과 어블레이션 차이는 [GAN 보고서](reports/GAN_ARCHITECTURE_REPORT.md)에 기록합니다.

CPU 기본값은 threads4/inter-op1, workers0, batch1, FP32입니다. RSS+자식 프로세스 3GiB 및
시스템 가용 메모리 1.5GiB 경계에서 중단하고 체크포인트를 저장합니다. 각 설정에 최대 시간과
최대 step이 있습니다. SIGINT/SIGTERM도 step 경계에서 체크포인트를 남깁니다.

```bash
uv run hcgan profile --device cpu --patch-size 64 --threads 2 --run runs/profile_new_t2
uv run hcgan profile --device cpu --patch-size 64 --threads 4 --run runs/profile_new_t4
uv run hcgan profile --device cpu --patch-size 64 --threads 6 --run runs/profile_new_t6
uv run hcgan train --config configs/cpu_tiny.yaml --resume runs/cpu_tiny/checkpoint_000050.pt --run runs/resume_new
uv run hcgan train --config configs/experiments/a6.yaml --run runs/custom_new
```

체크포인트는 G/D·optimizer·scheduler·scaler·step·RNG·config/manifest/taxonomy hash·Git commit을
저장합니다. 신뢰할 수 있는 로컬 체크포인트만 로드합니다. 동일 설정으로 재개하며 설정/데이터
변경을 감지하면 차단합니다. 해상도별 ROI 포함 여부를 사전 검사하며 해상도에 따라 사용 가능한
패치 수가 달라집니다. 부적격 패치 수를 실행 summary에 기록합니다.

```bash
uv run hcgan generate --checkpoint runs/cpu_tiny/checkpoint.pt --policy rare --count 100
uv run hcgan quality-check
uv run hcgan export-dataset --format coco
uv run hcgan export-dataset --format yolo --include-review
uv run hcgan generate --checkpoint runs/cpu_tiny/checkpoint.pt --policy unseen --count 100 --destination artifacts/unseen
```

생성 위치가 없는 경우 명시적 오류/실패 수를 기록합니다. 생성물은 학습된 Generator를 사용해도
DEV_ONLY이며, 자동 검수 통과 시에도 REVIEW_REQUIRED입니다. 신규 형태는 별도 Synthetic ID와
NOVEL_EVAL_ONLY로 구분합니다. COCO는 기존 0–140 ID를 그대로 보존하고 segmentation RLE를 저장합니다.
YOLO 정규화 BBox와 이미지·라벨을 제공합니다. 기본 export는 APPROVED만 포함하므로 수동 승인 전
0개일 수 있습니다. `--include-review`는 개발 검토용입니다. 합성 불량을 이상탐지 정상 학습에
자동 추가하지 않습니다. 5시점 물리 대응이 검증되지 않았으므로 모든 생성물은 단일 시점입니다.

8GB GPU 팀원은 CPU 환경과 분리된 `.venv-gpu`를 구성합니다. 드라이버에 맞는 공식 CUDA index를
확인한 뒤 `bash environments/install_gpu.sh <공식 CUDA wheel index URL>`을 실행하세요.
이 스크립트는 로컬 CPU 개발 PC에서 실행하지 않았고 CUDA 버전은 임의 확정하지 않았습니다.
GPU 환경에서 `uv run`은 CPU 프로젝트 lock을 다시 동기화할 수 있으므로 별도 환경 실행 파일을 씁니다.

```bash
.venv-gpu/bin/hcgan doctor
.venv-gpu/bin/hcgan profile --device cuda --patch-size 128 --batch-size 1
.venv-gpu/bin/hcgan profile --device cuda --patch-size 256 --batch-size 1
# batch-size 2,4도 각각 별도 측정합니다. 목표 peak reserved/allocated <=7GiB.
# 공통 매니페스트·ROI·품질 및 GPU 검증 후 사용자 승인 시에만 본 학습:
.venv-gpu/bin/hcgan train --config configs/experiments/gpu_a0.yaml
.venv-gpu/bin/hcgan train --config configs/experiments/gpu_a6.yaml
```

`configs/experiments/a0.yaml`–`a7.yaml`과 `configs/augmentation_matrix.yaml`은 비교 설계입니다.
전체 어블레이션 본 학습은 수행하지 않았습니다. 학습량·합성 수량·증강 비율 통제는 비교 실험자가
고정해야 하며 설정 파일만으로 검증된 성능을 주장할 수 없습니다.

```bash
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run pytest -q
uv sync --group notebook
uv run jupyter lab notebooks
```

8개 Notebook은 로컬 경로를 설정해 실제 저장된 자산/수치/학습 로그를 탐색합니다.
저장된 결과가 없으면 부재를 표시하며 가상의 학습 곡선을 만들지 않습니다.
대용량 배열·영상·가중치·가상환경·개인 state는 Git에서 제외합니다. 원격 저장소/push는 사용하지 않습니다.

## MV-HCGAN 2인 병렬 개발

단일 시점 CPU 구현은 보존하고 멀티뷰 연구용 계약·명시적 Mock·24제품/120시점 DEV_ONLY Fixture를
추가했습니다. 최종 멀티뷰 GAN 연구 기능을 완성한 상태는 아닙니다.
[팀 빠른 시작](TEAM_QUICKSTART.md), [공통 인터페이스](COMMON_INTERFACE_SPEC.md),
[담당자 A](docs/developer_a/START_HERE.md), [담당자 B](docs/developer_b/START_HERE.md),
[준비 상태](reports/TEAM_DEVELOPMENT_READINESS.md)를 확인하세요. 새 코드/문서는 쉬운 한글 설명을 포함합니다.

공유 파일: share/MV_HCGAN_TEAM_BUNDLE.zip(전체 시작용), share/MV_HCGAN_SUPPLEMENTAL.zip(Git 제외 파생 자산).
원본 데이터셋·모델 가중치·가상환경·인증정보는 포함하지 않습니다. 이미 Git 코드가 있다면 supplemental만
추가하고 scripts/bind_shared_data.py로 자신의 데이터 root를 연결합니다. 기존 state가 있으면 덮어쓰지 않습니다.
