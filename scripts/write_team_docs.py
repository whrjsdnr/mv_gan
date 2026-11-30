"""검증된 현재 구현을 근거로 두 개발자의 한글 시작 문서를 생성합니다."""

import csv

from hcgan.common import ROOT


def write(path, text):
    p = ROOT / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


features = [
    (
        "데이터 로더",
        "VERIFIED",
        "src/hcgan/data.py",
        "실제 CPU 10/100/500 step; 단일 시점만 검증",
        "5시점 제품 lazy adapter 추가",
    ),
    (
        "제품 ID 파싱",
        "PARTIAL",
        "src/hcgan/geometry.py; data.py",
        "기존 선언 제품 분할 유지; 정상 OK/NORMAL ID 별칭 확인",
        "물리 제품 동일성·시점 간 인스턴스 확인",
    ),
    (
        "이미지·마스크 매칭",
        "VERIFIED",
        "src/hcgan/data.py",
        "원본 stem/metadata 및 실제 80 NG BBox 대조",
        "UNKNOWN 유지한 5시점 묶음",
    ),
    (
        "공통 30K 매니페스트",
        "BLOCKED",
        "reports/discovery.json",
        "master_manifest.csv 없음; 기존 v2=151050장",
        "권위 있는 30K suite 수령",
    ),
    (
        "141 클래스",
        "VERIFIED",
        "manifests/taxonomy.json",
        "111 NG +30 OK, ID 보존",
        "멀티뷰 입력 category/class 의미 검증",
    ),
    (
        "히트맵",
        "PARTIAL",
        "src/hcgan/spatial.py",
        "DEV_ONLY toothbrush/C1 base1+class3, 64²",
        "최종150개·품목별 5시점 비교",
    ),
    (
        "ROI",
        "PARTIAL",
        "src/hcgan/geometry.py",
        "후보 ROI와 64/128/256 포함 검사; 물리 표면 미검수",
        "부위·가시성·금지 영역 검수",
    ),
    (
        "위치 샘플러",
        "VERIFIED",
        "src/hcgan/spatial.py",
        "6정책·UNKNOWN·전체 마스크·분포·seed 테스트",
        "멀티뷰 공통 조건 연결",
    ),
    (
        "Morphology",
        "PARTIAL",
        "src/hcgan/morphology.py",
        "Bezier/Polyline/Perlin/복합/변형 기능 테스트",
        "형태 파라미터의 물리적 의미·투영",
    ),
    (
        "Generator",
        "VERIFIED",
        "src/hcgan/models.py",
        "실제 CPU G update; 500 step",
        "Shared G 기준선·fusion 비교",
    ),
    (
        "Discriminator",
        "VERIFIED",
        "src/hcgan/models.py",
        "실제 CPU D update; RF31",
        "멀티뷰 D·결측 시점 처리",
    ),
    (
        "Heatmap Encoder",
        "VERIFIED",
        "src/hcgan/models.py",
        "A6 10-step 실제 custom 모듈 시험",
        "멀티뷰 특징 결합",
    ),
    (
        "SPADE",
        "VERIFIED",
        "src/hcgan/models.py",
        "Shape·tiny mask·gradient 및 A6 smoke",
        "시점별/공동 주입 비교",
    ),
    (
        "Residual/Alpha",
        "VERIFIED",
        "src/hcgan/models.py",
        "정상 외부영역 MAE0; RGB change 별도",
        "보이지 않는 시점 보존",
    ),
    (
        "손실 함수",
        "PARTIAL",
        "src/hcgan/losses.py",
        "non-sat 실제학습; LSGAN/WGAN-GP는 단위 gradient 시험",
        "멀티뷰 일관성/가시성 손실",
    ),
    (
        "CPU 학습",
        "VERIFIED",
        "src/hcgan/training.py",
        "128px500step77.9s RSS567MiB; GPU 미검증",
        "제품 batch1 순차/공동 Gradient 비교",
    ),
    (
        "Checkpoint",
        "VERIFIED",
        "src/hcgan/training.py",
        "50→100 replay G/D 차이0",
        "멀티뷰 topology/조건 버전 추가",
    ),
    (
        "합성 생성",
        "PARTIAL",
        "src/hcgan/quality.py",
        "실제 학습 G로 생성; 색 아티팩트 관찰",
        "5시점 제품 합성·질감 개선",
    ),
    (
        "품질 검수",
        "PARTIAL",
        "src/hcgan/quality.py",
        "수치검수·수동 패널·1건 REJECTED",
        "물리 검수·다양성/중복/시점 일관성",
    ),
    (
        "COCO Export",
        "VERIFIED",
        "src/hcgan/quality.py",
        "12장 개발용 export; 기존 ID·RLE",
        "제품 그룹 추적 확장",
    ),
    (
        "YOLO Export",
        "VERIFIED",
        "src/hcgan/quality.py",
        "12장 개발용 export; val=None",
        "제품 train provenance 추가",
    ),
    (
        "시점 대응/투영",
        "MISSING",
        "src/hcgan/spatial/correspondence.py; projection.py",
        "NOT_IMPLEMENTED 명시",
        "개발자 A 핵심 연구",
    ),
    (
        "Cross-view fusion/멀티뷰 손실",
        "MISSING",
        "src/hcgan/generative/feature_fusion.py",
        "NOT_IMPLEMENTED 명시",
        "개발자 B 핵심 연구",
    ),
]
with (ROOT / "reports/implementation_inventory.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(["feature", "status", "source", "evidence", "remaining"])
    writer.writerows(features)
write(
    "reports/EXISTING_IMPLEMENTATION_AUDIT.md",
    """# 기존 구현 감사

CPU 기준 보존 커밋: 83775de. 소스와 테스트, 실제 runs 및 reports를 대조했습니다.
기존 reports/FINAL_CPU_READINESS.md와 CPU_TRAINING_RESULTS.md는 최초 조사 때 없었습니다.
실제 동등 보고서는 FINAL_TRAINING_READINESS.md와 GAN_TRAINING_VALIDATION.md이며, 새 별칭 문서는
이를 안내할 뿐 과거에 존재했다고 주장하지 않습니다. 구현 상태 표는 implementation_inventory.csv입니다.

실측: 52개 기존 회귀 테스트 통과. 실제 Real-IAD 100step64px와 500step128px, custom10step,
256px3step, checkpoint replay를 확인했습니다. 생성 품질은 미확보이고 1건 색 아티팩트로 거절했습니다.
문서만 보고 멀티뷰 GAN·150개 최종 히트맵·GPU 검증이 완료되었다고 분류하지 않았습니다.

제품 ID 주의: 기존 정상 product_id는 category/OK/NORMAL/S번호이고 실제 폴더는 category/OK/S번호입니다.
계약은 이 명시적인 기존 별칭을 지원하면서 원본 product_id와 split을 유지합니다. 실제 물리 제품 동일성은
아직 독립적으로 증명하지 못했습니다. 최초 계약 시험의 1건 실패는 이 차이를 드러냈으며 테스트를 삭제하지
않고 경로 어댑터를 수정했습니다.

보정 자료 조사: MV/mv_analysis, configs, docs, schemas에서 calibration/intrinsic/extrinsic/CAD/depth/
instance_id를 검색했습니다. 발견된 calibration은 모델 점수/threshold 보정이며 카메라 보정이 아닙니다.
카메라 내·외부 파라미터, CAD, 깊이, 동일 불량의 cross-view instance ID는 이 범위에서 확보하지 못했습니다.
Connected Component ID와 제품 ID를 시점 간 동일 불량 ID로 재해석하지 않습니다. GUI 근사 표면도 정답이 아닙니다.
""",
)
write(
    "reports/REUSABLE_MODULES.md",
    """# 재사용할 구현

- data.py: lazy RGB/mask/heat loading, 제품 split, 141 mapping, patch-size eligibility.
- geometry.py: 원본 XYXY exclusive, mask>0, Connected Components, 후보 ROI, crop/resize.
- spatial.py: 관측 count/UNKNOWN/6정책. morphology.py: 절차적 조건 마스크/기존 마스크 변형.
- models.py: Generator/ConditionEncoder/HeatmapEncoder/SPADE/Local 및 optional Global D.
- losses.py, training.py: gradient 검증된 독립 손실, 제한된 CPU 학습, checkpoint/RNG replay.
- quality.py: 수치 QC, 실제 change, 검토 패널, 141 ID 유지 COCO/YOLO.

spatial/*.py와 generative/*.py의 재사용 진입점은 위 구현을 import하며 복제하지 않습니다.
common.py/spatial.py는 파일 본체를 유지하고 __path__ namespace만 확장하여 하위 모듈을 지원합니다.
기존 CLI/체크포인트를 변경하는 대규모 이동은 없습니다. 새 파일의 설명과 주석은 한글입니다.
""",
)
write(
    "reports/REMAINING_DEVELOPMENT_SCOPE.md",
    """# 실제 남겨둔 연구 범위

A: 가시성 추정(관측 집계와 구분), 통계/ORB/SIFT/부위/근사 표면 대응, 조건부 허용 영역,
공통 조건의 실제 5시점 마스크 투영과 공간 검수. Affine/Homography는 평면성과 공통 표면이
검증된 사례에만 비교합니다. 정답이 없으면 대응 오차는 N/A이고 검토/통계 근거만 기록합니다.
B: Shared G 기준선의 학습 비교, cross-view pooling/concat/gated/attention, 멀티뷰 D,
멀티뷰 일관성/가시성 손실, 공동 Gradient/재계산/메모리 최적화, 질감·안정성 개선.
공동: 실제 A→B 연결, 제품 합성/검수/export, downstream 검출 실험과 제품 F1/FNR/FPR.

이번 준비에서 모두 완성하지 않습니다. placeholder는 NOT_IMPLEMENTED이며 자동 Mock 대체가 없습니다.
공통30K 부재는 최종 학습 차단이지만 DEV_ONLY Fixture와 명시적 Mock 기반 독립 개발을 막지는 않습니다.
""",
)
write(
    "reports/FINAL_CPU_READINESS.md",
    "# CPU 보고서 경로 안내\n\n멀티뷰 준비 단계에서 추가한 별칭입니다. 기존 실측은 [FINAL_TRAINING_READINESS.md](FINAL_TRAINING_READINESS.md)를 보세요. CPU 검증은 GPU/최종 학습 준비가 아닙니다.\n",
)
write(
    "reports/CPU_TRAINING_RESULTS.md",
    "# 실제 CPU 학습 기록 안내\n\n새 별칭 문서입니다. 기존 실측은 [GAN_TRAINING_VALIDATION.md](GAN_TRAINING_VALIDATION.md), 수치 원본은 training_runs/*/summary.json입니다.\n",
)
write(
    "TEAM_QUICKSTART.md",
    """# 두 개발자 빠른 시작

데이터셋은 이미 공유되어 있습니다. ZIP에는 원본 이미지·모델 가중치·가상환경이 없습니다.
코드와 supplemental ZIP을 같은 작업 폴더에 풀고 Python3.12/uv를 사용하세요.

```bash
uv sync --locked
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
uv run hcgan spatial doctor
uv run hcgan generative doctor
uv run hcgan integration validate-contracts --provider mock
uv run hcgan integration validate-fixtures --data-root /자신의/Real-IAD/dataset
```

A는 docs/developer_a/START_HERE.md와 CODEX_TASK_PROMPT.md부터 읽습니다.

```bash
uv run pytest tests/spatial tests/contracts
uv run hcgan spatial analyze-multiview --data-root /자신의/Real-IAD/dataset
uv run hcgan spatial analyze-visibility
uv run hcgan spatial preview-projection --provider mock
uv run hcgan spatial export-conditions --provider mock --data-root /자신의/Real-IAD/dataset
```

B는 docs/developer_b/START_HERE.md와 CODEX_TASK_PROMPT.md부터 읽습니다.

```bash
uv run pytest tests/generative tests/contracts
uv run hcgan generative validate-input --provider mock
uv run hcgan generative preview --provider mock --generator mock
uv run hcgan generative smoke-test --device cpu --provider mock
```

실제 A Export를 읽는 경로:
```bash
uv run hcgan generative validate-input --provider mock --conditions artifacts/team/spatial_conditions.json --data-root /자신의/Real-IAD/dataset
```
위 Export가 실제 영상 + Mock 조건인 경우만 provider mock을 사용합니다. 실제 A 조건이면 real을 명시합니다.
기존 실제 단일 시점 baseline은 supplemental의 portable manifests를 연결한 뒤 실행합니다.

```bash
uv run python scripts/bind_shared_data.py --data-root /자신의/Real-IAD/dataset --supplement-dir supplemental
uv run hcgan generative train --config configs/generative/cpu_baseline.yaml
```

provider real/기존 멀티뷰 공간모듈은 아직 NOT_IMPLEMENTED(종료3)입니다. 실패를 Mock으로 숨기지 않습니다.
기존 실제 CPU 가중치는 공유하지 않습니다. 위 기준선 학습 또는 본인의 체크포인트를 명시하세요.
CPU 결과를 8GB GPU 검증으로 사용하지 마세요. CUDA 설치는 environments/install_gpu.sh 별도 환경입니다.
""",
)
write(
    "COMMON_INTERFACE_SPEC.md",
    """# 공통 인터페이스 v1

실행 가능한 정의: src/hcgan/contracts/types.py / validation.py. 설정: configs/common/contracts.yaml.

| 계약 | 의미 |
|---|---|
| MultiViewProduct | product/category/split/고정 C1~C5 상대 경로·shape·제품 라벨·시점 라벨·주석상태·manifest SHA |
| SharedDefectCondition | 공통 불량 ID, 기존 0..110 또는 별도 novel ID, 정책/부위/정규 위치/마스크/면적/라디안 방향/강도/seed/geometry/version |
| ViewDefectCondition | visibility/confidence, bool target/ROI, K×64² 수치 heatmap, 목표 bbox, 원본 patch bbox, 투영값/방법/신뢰도/3×3 변환 |
| MultiViewGANInput | 논리 [B,5,3,H,W], mask/ROI [B,5,1,H,W], heat [B,5,K,64,64], z[B,Z], ids/visibility/valid 및 lazy loader |
| MultiViewGANOutput | synthetic/source 제품 ID, 5개 image/residual/alpha/실제 change/target/bbox, 공통·시점 조건, checkpoint SHA/버전/seed/QC |

C1~C5 순서는 고정입니다. class111..140은 정상 품목이며 불량 ID로 쓰지 않습니다.
K=5 순서는 H, confidence, rare, unseen, ROI입니다. 기존 단일 시점은 H, rare, unseen, confidence, ROI이므로
ExistingGeneratorAdapter가 [0,2,3,1,4]로 명시적으로 재배열합니다. Z=8은 공통 설정에서 읽습니다.
채널 순서/가시성 정의 변경은 계약 버전 변경과 공동 승인이 필요합니다.

VISIBLE=1, PARTIALLY_VISIBLE=.5, NOT_VISIBLE=0(valid=True), UNKNOWN=0(valid=False).
UNKNOWN은 정상 정답이 아닙니다. 보수적 adapter는 생성을 보류하고 원본을 보존하며 상태는 UNKNOWN으로 유지합니다.
FULL_IMAGE_NORMALIZED 64² 히트맵과 PATCH 좌표 마스크를 혼용하지 않습니다. patch_bbox는 원본
XYXY exclusive이고 original_to_patch 3×3 행렬과 원본 shape를 함께 전달합니다.
현재 Generic Generator 입력은 정사각 Patch64/128 기준입니다. Adapter는 실제 공간 정합성을 증명하지 않습니다.

RGB가 동시에 다섯 장 메모리에 있을 필요는 없습니다. images=None과 load_view(j)로 전달하고
iter_views()가 한 장씩 Shape/finite/range를 검사합니다. dense 입력도 지원하되 시점 순서/shape가 같아야 합니다.
작은 마스크 소실·ROI 위반·가시성 모순·오염된 split·틀린 class/category는 예외로 처리합니다.

Export: integration.pipeline.export_conditions → adapters.condition_json.load_conditions.
JSON은 숫자 배열/좌표/원본 상대경로/버전/출처를 저장하고 원본 이미지는 포함하지 않습니다.
B는 구조 검사와 실제 lazy RGB 로딩 검사를 구분해야 합니다. 변환/geometry의 물리적 정당성은 A 검수 대상입니다.
""",
)
write(
    "MULTIVIEW_ARCHITECTURE.md",
    """# MV-HCGAN 목표 구조와 현재 경계

```mermaid
flowchart LR
  Data[공유 Real-IAD / 고정 매니페스트] --> A[A: 5시점 그룹·관측·공간 대응]
  A --> Contract[공통 제품/불량/시점 조건 계약]
  Mock[명시적 Mock Spatial Provider] --> Contract
  Contract --> B[B: Shared G·공통 z·view embedding]
  B --> Research[미구현: Cross-view fusion·MV D·일관성 손실]
  B --> Output[5시점 제품 출력 계약]
  Contract --> Overlay[A용 Mock Overlay]
  Output --> Joint[공동 수동 검수·제품 export·검출 실험]
```

현재 기존 GeneratorAdapter는 같은 단일 시점 G와 z를 시점별로 호출하는 연결 기준선입니다.
Shared latent 사용만으로 시점 간 물리 일관성이 생기지는 않습니다. Real Spatial/Real MV G는 미구현입니다.
동일 불량 instance 대응 정답, 카메라 보정, CAD, 깊이는 확보하지 못했습니다.
5시점 공통 특징 손실을 시점별 독립 backward로 대체하면 Gradient가 달라집니다. B는 전체 graph 유지,
특징 재계산, checkpointing 또는 명시적 detached memory의 서로 다른 목적함수를 구분해야 합니다.
""",
)
write(
    "TEAM_DEVELOPMENT_GUIDE.md",
    """# 팀 개발 안내

현재 준비 상태와 실제 검증은 reports/TEAM_DEVELOPMENT_READINESS.md를 보세요.
소스에는 입력·출력과 처리 이유를 한글 주석으로 설명했습니다. Python 타입의 B=제품 batch,
C=채널, H/W=픽셀 높이/너비, K=히트맵 채널, Z=공통 난수 벡터 길이입니다.

A는 spatial, B는 generative를 소유합니다. contracts/common 변경은 함께 합의하고 develop에 반영합니다.
adapters/integration/export는 공동 소유입니다. 기존 단일 시점 파일과 runs/artifacts는 보호합니다.
A는 MockGenerator, B는 MockSpatialProvider를 명시적으로 선택해 독립적으로 시작할 수 있습니다.
Mock 통과와 실제 모델 연결 통과를 구분하며 최종 real+real 통합은 아직 완료하지 않았습니다.

소규모 Fixture는 기존 Train의 3품목24제품120이미지이며 DEV_ONLY입니다. 실제 데이터 root만 팀원별로
설정합니다. 원본 데이터는 수정·복사·Git 포함하지 않습니다. 공통30K가 제공되면 중복/분할을 다시 검사하고
DEV_ONLY 학습 가중치를 최종 비교에 재사용하지 않습니다. 합성 불량은 Train에만 추가하며 기존 Val/Test와
정상-only 이상탐지 학습 데이터는 변경하지 않습니다.

CPU: threads4/inter-op1/OpenCV1/workers0/FP32/batch제품1/64 또는128. 기존 측정은
64px 4threads 약.112s/step, 128px500step 평균.154s/step, RSS약567MiB입니다. 이는 단일 시점 수치이며
5시점 공동 학습 시간/VRAM 보장이 아닙니다. GPU8GB는 별도 측정하고 full training은 승인 후 시작합니다.
""",
)
write(
    "docs/common/MODULE_OWNERSHIP.md",
    """# 파일 수정 책임

| 경로 | 소유자 | 수정 원칙 |
|---|---|---|
| src/hcgan/spatial/*.py | A | 그룹/관측/가시성/대응/샘플링/형태/투영/공간 QC |
| configs/spatial, tests/spatial, notebooks/spatial, reports/spatial | A | 동일 Fixture/seed와 실제 실행 근거 |
| src/hcgan/generative/*.py | B | G/D/fusion/손실/학습/모델 QC |
| configs/generative, tests/generative, notebooks/generative, reports/generative | B | 같은 공간 조건을 고정한 비교 |
| src/hcgan/contracts/*.py, common/*.py, configs/common, tests/contracts | 공동 승인 | 버전/마이그레이션/양쪽 테스트 |
| adapters/*.py, integration/*.py, team_cli.py, tests/integration | 공동 | Mock/real 출처를 유지 |
| docs/developer_a | A | 시작 문서·실험·보고서 |
| docs/developer_b | B | 시작 문서·실험·보고서 |
| pyproject.toml, uv.lock, cli.py, AGENTS.md, 공통 문서 | 공동 | 의존성과 CLI 회귀 검사 |
| 기존 data/geometry/models/losses/training/quality/morphology/common.py/spatial.py | 보호·공동 | 재사용 우선, 로직 변경 시 기존 회귀 테스트 |
| 기존 runs/artifacts 및 ~/MV, ~/agent | 수정 금지 | 신규 실행은 다른 출력 폴더 |

common.py/spatial.py의 namespace 확장은 하위 폴더 추가를 위한 호환 처리입니다. 기존 함수를 복제하지 않았습니다.
업무량 조정을 위해 A가 공간 QC 외에 생성 경계/근접중복의 수치 분석과 비교 그래프를 담당하고,
B가 differentiable loss·공동 Gradient·학습 안정성을 담당합니다. 모델의 gradient 코드를 A에게 떠넘기지 않습니다.
""",
)
write(
    "docs/common/CONTRACT_CHANGE_POLICY.md",
    """# 공통 계약 변경 절차

초기 계약은 이번 준비 작업에서 작성되었습니다. 이후 계약 변경은 A/B가 변경 목적과 영향 예제를 함께 확인합니다.
1. 변경 제안에 이전/이후 Shape·채널·단위·UNKNOWN·좌표·버전·기존 checkpoint 호환성을 기록합니다.
2. contracts/common 수정은 develop의 별도 작은 커밋으로 작성하고 A/B tests와 기존 회귀를 실행합니다.
3. 기존 JSON/Fixture의 읽기 호환이 깨지면 버전 증가와 마이그레이션을 함께 제공합니다.
4. 양쪽 feature 브랜치가 같은 계약 커밋을 반영한 뒤 각 연구 구현을 진행합니다.
5. real 구현 실패를 Mock으로 감추거나 UNKNOWN을 정상으로 바꾸는 변경은 허용하지 않습니다.
""",
)
write(
    "docs/common/GIT_WORKFLOW.md",
    """# 로컬 Git 병렬 개발

CPU 보존 기준: 83775de. 이번 준비 완료 커밋을 main/develop/두 feature의 동일 시작점으로 사용합니다.
실제 해시/브랜치 일치 검증은 공유 ZIP의 BRANCH_STATE.json과 reports/TEAM_DEVELOPMENT_READINESS.md를 확인하세요.
기존 origin은 보존하며 remote 변경/push는 사용자가 직접 관리합니다. 강제 reset/push는 하지 않습니다.

```bash
git log -3 --oneline
git branch --list
# 담당자별 독립 디렉터리가 필요할 때 사용자가 실행합니다. 이번 작업에서는 만들지 않았습니다.
git worktree add worktrees/spatial feature/multiview-spatial
git worktree add worktrees/generative feature/multiview-generative
```

각 worktree에서 uv sync --locked를 실행합니다. 원본 dataset은 같은 read-only 경로를 공유합니다.
무시된 분석 배열·baseline manifest는 supplemental을 별도 연결합니다. .venv를 worktree 간 공유하지 않습니다.
A/B는 자기 소유 경로를 우선 수정하고 공통 변경은 develop에서 작게 합의합니다.
merge 전 두 feature가 같은 contract version을 쓰는지 검사합니다. 재학습 결과/데이터/weights는 커밋하지 않습니다.
Git 원격 작업은 이 문서의 자동 실행 범위가 아닙니다.
""",
)
write(
    "docs/common/MERGE_CHECKLIST.md",
    """# 통합 전 확인

- 같은 contract version/K/Z/채널 순서/시점 순서인가?
- category/class/제품 ID와 source Train split이 보존되는가?
- UNKNOWN이 supervised negative로 들어가지 않는가?
- 전체 마스크가 실제 후보 ROI/허용 영역 안에 있는가?
- 단위·원본/patch/64² 변환·geometry status가 명확한가?
- Mock과 실제 데이터/모델 출처가 독립적으로 기록되는가?
- 불가시/UNKNOWN 시점이 보존되고 실제 change와 target이 구분되는가?
- 공동 특징 손실의 Gradient/재계산/메모리 정책을 검증했는가?
- pytest 전체, 담당자 테스트, ruff, 제한된 CPU 기능 시험이 통과하는가?
- GPU 수치를 CPU에서 추정 확정하지 않았는가?
- 신규 실행 폴더를 사용하고 기존 데이터/학습 결과/원격 설정을 보존했는가?
""",
)
A = [
    (
        "A1",
        "제품 단위 5시점 분석",
        "멀티뷰 주석/표본 선택/누수",
        "multiview_dataset.py, data.py",
        "제품·시점 CSV → MultiViewProduct",
        "완전5시점/중복/원본 Train/ID 별칭/상대경로 검사",
        "누락 시점은 명시적 실패, 제품24개 Fixture 통과",
    ),
    (
        "A2",
        "동시 관측·가시성 분석",
        "조건부 확률/결측 자료/표본 편향",
        "cooccurrence.py, visibility.py",
        "KNOWN/MISSING 주석 → count/known/확률/가시성",
        "UNKNOWN 제외 분모와 정상·NG 시점 라벨 구분",
        "빈 분모 NaN, 동일 인스턴스 정답으로 오해하지 않음",
    ),
    (
        "A3",
        "시점 대응 비교",
        "ORB/SIFT, Affine/Homography 가정, epipolar 개념",
        "geometry.py, correspondence.py(미구현)",
        "제품5시점/검토 대응점 → 변환·신뢰도·상태",
        "통계/특징점/부위/근사 표면, 평면/비평면 실패 비교",
        "보정/정답 없으면 오차 N/A, 추정 방법과 실패 원인 기록",
    ),
    (
        "A4",
        "희소·미관측 위치 선정",
        "확률 가중치/관측 신뢰도/분포 검정",
        "sampling.py → 기존 spatial.py",
        "GT H/count/ROI/부위 → 위치 정책",
        "Random/Frequency/Rare/Unseen/Hybrid 동일seed·동일수량",
        "UNKNOWN0채택, 전체 마스크 포함, 목표 분포 검증",
    ),
    (
        "A5",
        "형태·공통 조건 생성",
        "형태학/스켈레톤/조건 정규화",
        "morphology.py → 기존 morphology",
        "실제 mask 통계 → SharedDefectCondition",
        "기존 변형/Bezier/Perlin/복합, 기존class 또는 novel 분리",
        "면적/방향/강도 단위·원본141 ID 유지",
    ),
    (
        "A6",
        "시점별 마스크 투영",
        "가시성/좌표 프레임/부분 가림",
        "projection.py(미구현), contracts",
        "공통 조건/대응 추정 → ViewDefectCondition×5",
        "통계적/부위/평면 한정 affine·homography/근사표면",
        "ROI/마스크 전체/가시성/transform 검증, MOCK과 real 분리",
    ),
    (
        "A7",
        "공간 및 수치 품질 검수",
        "측정오차/coverage/불확실성",
        "validation.py, 기존 quality.py",
        "5조건/수동검토 → 통과·실패·검토사유",
        "ROI 위반·공간coverage·희소비율·중복/경계 수치 분석",
        "정답 없는 위치오차를 만들지 않고 실패사례 패널 보존",
    ),
    (
        "A8",
        "GAN 입력 Export",
        "자료 계약/버전/재현성",
        "integration.export_conditions, adapters.condition_json",
        "검증 조건 → 숫자 JSON/manifest SHA",
        "B loader roundtrip, lazy 실제 이미지 확인",
        "tests/contracts·spatial·integration 통과",
    ),
]
B = [
    (
        "B1",
        "단일 시점 기준선 재검증",
        "conditional GAN/비대응 적대학습",
        "data/models/losses/training.py",
        "Patch B×3×64/128 → loss/checkpoint",
        "기존 non-sat·RF31 재사용, 실제데이터10step와 Mock 시험 구분",
        "G/D update/정상영역보존/재개/hash 검증",
    ),
    (
        "B2",
        "Shared G와 View Embedding",
        "공유 가중치/conditional embedding",
        "generator.py, view_embedding.py → models",
        "한 시점 [B,3,H,W]+view_id → residual/alpha",
        "분리G/공유G, view embedding 유무",
        "같은 G 객체 사용, 시점순서·batch1 Shape 검증",
    ),
    (
        "B3",
        "공통 latent 제품 생성",
        "잠재변수/조건 독립성",
        "shared_latent.py, ExistingGeneratorAdapter",
        "z[B,Z]를5시점 재사용 → 출력 계약",
        "공유z/시점별z 동일 조건 비교",
        "시드재현·공통불량ID·UNKNOWN/불가시 보존",
    ),
    (
        "B4",
        "Heatmap/SPADE",
        "공간조건 정규화/소불량 보존",
        "heatmap_encoder.py, spade.py",
        "H/conf/rare/unseen/ROI [B,5,5,64,64] → 국소조건",
        "concat/별도encoder/부분·전체SPADE",
        "원본→patch 정합과 기존 채널 재배열 [0,2,3,1,4] 검증",
    ),
    (
        "B5",
        "Cross-view fusion",
        "pooling/concat/gating/cross-attention",
        "feature_fusion.py(미구현)",
        "5개 bottleneck feature → 공동 feature",
        "mean/max/concat/gated/저해상도 attention",
        "의도한 공동 graph gradient와 peakRAM/VRAM 비교",
    ),
    (
        "B6",
        "멀티뷰 Discriminator",
        "PatchGAN/제품 공동 판별/결측시점",
        "discriminator.py → 기존 Local D",
        "시점 feature+visibility_valid → 제품 score",
        "Local-only/pooled/멀티뷰 D",
        "UNKNOWN mask 처리, 생성/실제crop shortcut 점검",
    ),
    (
        "B7",
        "일관성·가시성 손실",
        "공동 gradient/대응 신뢰도/texture statistics",
        "losses.py → 기존 독립 손실",
        "real/fake/공간신뢰도/visibility → 스칼라 loss",
        "non-sat/LSGAN/WGAN-GP 대안, matching/texture/visibility",
        "각 손실 비영 gradient, 독립순차와 공동손실 gradient 비교",
    ),
    (
        "B8",
        "CPU/GPU 메모리 최적화",
        "AMP/accumulation/checkpointing/재계산",
        "trainer.py, 기존 training.py",
        "제품 batch1,64/128,base8/16 → 로그/checkpoint",
        "시점별독립/공동graph/재계산/gradient checkpoint",
        "RSS3GiB·가용1.5GiB·시간/step 제한, GPU8GB 실측만 인정",
    ),
    (
        "B9",
        "생성 품질·안정성 검증",
        "과적합/모드붕괴/latent diversity",
        "quality.py, 기존 수치QC",
        "출력 계약/원본5시점 → QC/비교",
        "고정공간조건에서 B-E0..E8, seed·budget 동일",
        "실제change/정상보존/시점일관성·수동검토, 가짜곡선 금지",
    ),
]
for who, steps in [("a", A), ("b", B)]:
    title = (
        "A: Multi-view Spatial Intelligence"
        if who == "a"
        else "B: Multi-view Generative Architecture"
    )
    owned = "spatial" if who == "a" else "generative"
    write(
        f"docs/developer_{who}/START_HERE.md",
        f"""# 개발자 {title}

먼저 TEAM_QUICKSTART.md → COMMON_INTERFACE_SPEC.md → MODULE_OWNERSHIP.md를 읽으세요.
자신의 브랜치: feature/multiview-{owned}. 소유 경로: src/hcgan/{owned}, configs/tests/notebooks/reports의 {owned} 하위입니다.
기존 단일 시점 구현을 복제하지 말고 재사용 진입점부터 따라가세요. 코드 한글 주석은 입력·처리 이유·출력 순서로 읽습니다.

```bash
uv sync --locked
uv run hcgan {owned} doctor
uv run pytest tests/{owned} tests/contracts
```

{"GAN 없이 MockGenerator로 공간조건 패널을 확인합니다." if who == "a" else "공간모듈 없이 명시적 MockSpatialProvider로 모델 Shape/Gradient를 확인합니다."}
본인의 CODEX_TASK_PROMPT.md를 새 Codex 세션에 전달하면 시작할 수 있습니다.
공통30K가 없으므로 현재 Fixture는 DEV_ONLY입니다. 원본 MV/agent, 기존 runs, remote는 변경하지 않습니다.
""",
    )
    text = f"# 개발자 {title} 단계별 계획\n\n추정 일정은 보고서의 범위이며 실제 작업시간 측정값이 아닙니다. 매 단계는 다음 공통 보고서 형식을 사용합니다.\n"
    text += "입력 SHA/제품·시점 수/분할/알고리즘 가정/비교 설정/실행명령/seed/측정 지표/실패사례/미확정 사항/다음 결정.\n\n"
    for code, purpose, theory, reuse, io, compare, accept in steps:
        text += f"## {code} — {purpose}\n\n- 목적: {purpose}\n- 필요한 이론: {theory}\n- 재사용 코드: {reuse}\n- 입력 → 출력/내부 연산: {io}\n- 구현·비교: {compare}\n- 테스트와 완료 기준: {accept}\n- 보고서: reports/{owned}/{code}_REPORT.md와 재현 가능한 CSV/JSON/실측 그래프.\n\n"
    write(f"docs/developer_{who}/DEVELOPMENT_PLAN.md", text)
    write(
        f"docs/developer_{who}/MODULE_SPEC.md",
        f"""# {title} 모듈 명세

공통 입력/출력의 필드는 COMMON_INTERFACE_SPEC.md와 실제 contracts/types.py가 기준입니다.
계약을 임의로 바꾸지 않고 각 모듈의 구현과 비교 결과를 아래 단계에 연결하세요.

"""
        + "\n".join(
            f"- {code} {purpose}: `{reuse}`; {io}; 완료={accept}."
            for code, purpose, theory, reuse, io, compare, accept in steps
        )
        + """

CPU는 H/W64 또는128, 제품batch1, base8/16, workers0입니다. 기존 baseline tensor와 모델은
멀티뷰 물리 대응을 보장하지 않습니다. NOT_IMPLEMENTED 부분은 본인이 직접 구현·비교할 핵심 연구입니다.
""",
    )
    write(
        f"docs/developer_{who}/ACCEPTANCE_CRITERIA.md",
        f"# {title} 완료 기준\n\n"
        + "\n".join(f"- [ ] {code}: {accept}." for code, _, _, _, _, _, accept in steps)
        + f"""

공통: tests/{owned}, contracts, integration 및 기존 전체 회귀 통과. UNKNOWN과 Mock 출처 유지.
실제 정답·학습·GPU 측정이 없는 결과를 채우지 않습니다. 전체 본 학습과 최종 배포는 별도 승인입니다.
""",
    )
    write(
        f"docs/developer_{who}/CODEX_TASK_PROMPT.md",
        f"""# 새 Codex 세션에 전달할 작업 프롬프트

당신은 MV-HCGAN의 개발자 {title}입니다. ~/gan의 AGENTS.md와 이 폴더 START_HERE.md,
DEVELOPMENT_PLAN.md, MODULE_SPEC.md, ACCEPTANCE_CRITERIA.md, COMMON_INTERFACE_SPEC.md를 먼저 읽으세요.
실제 파일·테스트와 reports/EXISTING_IMPLEMENTATION_AUDIT.md를 확인하고 문서만 보고 완료로 판단하지 마세요.
본인 경로는 src/hcgan/{owned} 및 configs/tests/notebooks/reports/{owned}입니다. 공통 contracts/common은
변경 제안과 양쪽 회귀 검토를 먼저 남기고 develop에서 합의합니다. 기존 단일 시점 코드를 재사용하세요.
현재 작업 브랜치가 feature/multiview-{owned}인지 확인하고 다른 사람의 변경을 덮어쓰지 마세요.
이번 세션은 단계 하나씩 구현·테스트·실험·보고서를 완성합니다. {"A1부터 A8" if who == "a" else "B1부터 B9"} 순서로 독립적으로 진행하세요.
공간/모델 의존성이 없으면 명시적 Mock을 사용하되 실제 GAN/실제 기하학으로 보고하지 마세요.
코드에는 초보 팀원이 이해할 수 있는 쉬운 한글 함수 설명과 처리 이유를 적으세요.
원본 ~/MV, ~/MV/dataset, ~/agent와 기존 runs/artifacts는 읽기 전용이며 신규 결과는 새 경로에 저장하세요.
remote 추가·변경·push, CUDA 대용량 설치, 유료 서비스, 무제한 학습은 하지 마세요.
현재 3품목24제품 Fixture는 DEV_ONLY입니다. 공통30K가 없고 GPU 검증도 없습니다.
CPU4threads/inter-op1/workers0/FP32/64 또는128/batch1/RSS3GiB/가용1.5GiB를 지키고 step·시간을 제한하세요.
실행하지 않은 기능은 완료로 보고하지 말고 미구현은 NOT_IMPLEMENTED, 미확정 대응은 UNKNOWN/APPROXIMATE로 남기세요.
검증 명령: uv run pytest tests/{owned} tests/contracts tests/integration 및 uv run ruff check src tests scripts.
""",
    )
    write(
        f"DEVELOPER_{who.upper()}_TASKS.md",
        f"# 개발자 {title}\n\n세부 시작 문서: docs/developer_{who}/START_HERE.md. 독립 작업 프롬프트: docs/developer_{who}/CODEX_TASK_PROMPT.md.\n\n"
        + "\n".join(
            f"- {code}: {purpose} — {compare}." for code, purpose, _, _, _, compare, _ in steps
        ),
    )
write(
    "EXPERIMENT_COMPARISON_PLAN.md",
    """# 독립 연구 비교 계획

A는 동일한 GAN 입력 또는 Mock Overlay를 고정하고 공간 조건 생성 방법만 비교합니다.
A-E0 Random, E1 Frequency, E2 Rare, E3 Unseen, E4 Hybrid, E5 통계, E6 특징점,
E7 부위, E8 근사표면. 지표: 전체 마스크 ROI 위반률/유효율, rare/unseen 비율,
공간coverage, 가시성 정확도, 대응 오차, 조건 다양성, 처리시간. 정확도/오차는 독립 GT가 있을 때만 계산하고
없으면 N/A와 검토 근거를 남깁니다. 랜덤추정 위치를 정답으로 사용하지 않습니다.

B는 동일 Fixture·조건JSON·seed·합성수·최적화예산을 고정합니다. B-E0 단일시점, E1 shared G,
E2 shared z+view, E3 heat encoder, E4 SPADE, E5 fusion, E6 consistency, E7 MV D, E8 전체.
기준선에 이미 있는 residual/embedding을 중복 추가하지 말고 단계별 정확한 차이를 표로 기록합니다.
지표: 정상 MAE/SSIM, 실제change와 target 일치, texture similarity, latent diversity,
시점 조건 일관성, finite loss/gradient, 파라미터, CPU시간/RAM, GPU peak allocated/reserved.

재현 키: fixture SHA/contract version/config hash/git commit/seed/source train product IDs.
하나의 적대적 손실 family를 고정하고 non-sat/LSGAN/WGAN-GP는 별도 대안 실험으로 비교합니다.
성능 좋은 단일 이미지가 제품 단위 FNR/FPR 개선을 뜻하지 않습니다. 실험 설계만 준비했으며 본 실험은 미실행입니다.
""",
)
for who in ["a", "b"]:
    write(
        f"docs/developer_{who}/RESEARCH_EXPERIMENTS.md",
        f"# 개발자 {who.upper()} 실험\n\nEXPERIMENT_COMPARISON_PLAN.md의 {'A-E0~E8 공간' if who == 'a' else 'B-E0~E8 구조'} 비교를 수행하세요.\n\n고정할 항목: Fixture/조건/seed/제품 수/학습 예산. 바꿀 항목은 하나씩 기록합니다.\n각 실험은 config, 실제 실행 로그, CSV 지표, 실패 사례, 가정·제약을 남깁니다.\n정답이 없는 기하학 오차 또는 실행하지 않은 GPU/학습 지표는 N/A입니다.\n",
    )
write(
    "JOINT_INTEGRATION_PLAN.md",
    """# 공동 통합 순서

1. A 조건 Export와 fixture/contract/hash/geometry/UNKNOWN 검증.
2. B 입력계약 검사 후 실제 lazy RGB Shape/좌표 확인.
3. 실제 Spatial Provider 연결. 미완료 시 종료3이며 Mock을 자동 반환하지 않음.
4. 실제 MV Generator 연결. 기존 단일 시점 adapter 연결과 구분.
5. 단일 제품 C1~C5 합성 및 공통 ID/latent/가시성/실제change 검증.
6. 전체 mask ROI/부위/가시성 검수와 불가시·미확정 시점 보존.
7. CPU 실제 소규모 학습과 checkpoint/RNG/조건버전 추적.
8. GPU8GB 실제 allocated/reserved/시간 측정. CPU로 GPU 수치 확정 금지.
9. 수동 제품 단위 QC와 클래스/novel 분리.
10. 제품 provenance를 유지한 COCO/YOLO export.
11. 원래 Train에만 합성 증강을 넣어 같은 검출 모델/수량/학습량 비교.
12. 변경하지 않은 실제 Test에서 제품 F1/FNR/FPR. threshold는 원래 validation만 사용.

시점 간 동일 불량 instance 정답/보정정보가 없으면 해당 일관성 평가는 통계/근사임을 표시합니다.
기존 Val/Test 변경 및 정상-only 이상탐지 학습에 합성 불량 자동 편입은 금지합니다.
""",
)
print("한글 팀 문서와 구현 감사 표를 생성했습니다.")
