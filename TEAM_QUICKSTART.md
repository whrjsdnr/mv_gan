# 두 개발자 빠른 시작

데이터셋은 이미 공유되어 있습니다. ZIP에는 원본 이미지·모델 가중치·가상환경이 없습니다.
코드와 supplemental ZIP을 같은 작업 폴더에 풀고 Python3.12/uv를 사용하세요.

```bash
uv sync --locked
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# 새 작업 폴더에서 최초 1회만 실행합니다. 기존 state가 있으면 덮지 말고 이 줄을 건너뜁니다.
uv run python scripts/bind_shared_data.py --data-root /자신의/Real-IAD/dataset --supplement-dir supplemental
uv run hcgan spatial doctor
uv run hcgan generative doctor
uv run hcgan integration validate-contracts --provider existing --data-root /자신의/Real-IAD/dataset
uv run hcgan integration validate-fixtures --data-root /자신의/Real-IAD/dataset
```

A는 docs/developer_a/START_HERE.md와 CODEX_TASK_PROMPT.md부터 읽습니다.

```bash
uv run pytest tests/spatial tests/contracts
uv run hcgan spatial analyze-multiview --data-root /자신의/Real-IAD/dataset
uv run hcgan spatial analyze-visibility
uv run hcgan spatial preview-projection --provider mock --data-root /자신의/Real-IAD/dataset
uv run hcgan spatial export-conditions --provider existing --data-root /자신의/Real-IAD/dataset
```

B는 docs/developer_b/START_HERE.md와 CODEX_TASK_PROMPT.md부터 읽습니다.

```bash
uv run pytest tests/generative tests/contracts
uv run hcgan generative validate-input --provider existing --data-root /자신의/Real-IAD/dataset
uv run hcgan generative preview --provider existing --generator mock --data-root /자신의/Real-IAD/dataset
uv run hcgan generative smoke-test --device cpu --provider existing --run runs/my_real_smoke
```

실제 A Export를 읽는 경로:
```bash
uv run hcgan generative validate-input --provider existing --conditions artifacts/team/spatial_conditions.json --data-root /자신의/Real-IAD/dataset
```
existing은 실제 관측 마스크를 보존한 비정합 기준선입니다. 검증된 실제 A 대응 모듈이 완성되면 real로 구분합니다.
기존 실제 단일 시점 baseline은 supplemental의 portable manifests를 연결한 뒤 실행합니다.

```bash
# 위의 최초 데이터 연결이 완료된 상태에서 실행합니다.
uv run hcgan generative train --config configs/generative/cpu_baseline.yaml
```

provider real은 아직 NOT_IMPLEMENTED(종료3)입니다. existing은 실제 영상/주석을 읽는 기준 Adapter입니다. 실패를 Mock으로 숨기지 않습니다.
기존 실제 CPU 가중치는 공유하지 않습니다. 위 기준선 학습 또는 본인의 체크포인트를 명시하세요.
CPU 결과를 8GB GPU 검증으로 사용하지 마세요. CUDA 설치는 environments/install_gpu.sh 별도 환경입니다.


## 실제 데이터 우선 정책

전체 데이터셋은 **30품목**입니다. Fixture는 그중 3품목에서 **24제품(품목당8), 120이미지**만
선정한 DEV_ONLY 개발 부분집합입니다. 공통30K를 대체하지 않으며 클래스/품목 수를 줄인 것이 아닙니다.
일반 CLI는 가상 정상 RGB나 임의 불량 패치를 만들지 않습니다. 실제 정상5시점 + 실제 NG 관측 마스크 +
실제 Fixture GT 히트맵을 사용합니다. existing은 이 비대응 관측 묶음 기준 Adapter이며 물리 투영의 정답이 아닙니다.
shared ID의 DEV_OBSERVATION_SET는 시험 조건 묶음 ID이고 동일 물리 불량 instance가 확인되었다는 뜻이 아닙니다.
마스크 누락은 UNKNOWN, 공통 방향0/강도.5는 개발 설정값이며 측정 정답이 아닙니다.
실제 마스크 전체가 정상 ROI에 들어가는 조합만 허용하고 조건을 만족하지 않으면 다른 품목을 명시하도록 실패합니다.
예를 들어 현재 전체5시점 검사에서 toothbrush는 호환 조합이 없어 자동으로 ROI/마스크를 수정하지 않습니다.
기본 관측 연결 예시는 bottle_cap입니다. 일반 계약/모델 시험은 합성 데이터셋을 export하지 않습니다.

Mock Overlay는 원본에 실제 주석의 위치·BBox를 표시하는 시각화이며 GAN 합성 결과가 아닙니다.
가상 Tensor는 단위 테스트의 Shape/gradient 경계 확인만을 위해 메모리에서 사용합니다. 가상 데이터 학습 경로는
비활성화했습니다. 초기 준비 중 실행한 Mock 기능 시험 이력은 보존하되 실제 학습 근거/공유 파생 자산에서 제외합니다.
팀원용 공유 ZIP에는 원본 데이터셋/가중치/가상 정상 이미지/합성 RGB 예시는 넣지 않습니다.

전체 시작용 ZIP 하나에 소스와 supplemental이 함께 들어 있습니다. 이미 Git 코드를 받은 팀원만
SUPPLEMENTAL ZIP을 추가로 받으면 됩니다. 두 ZIP을 중복 설치할 필요는 없습니다.
반복 학습은 `--run runs/새이름`을 지정하여 기존 실행 결과를 보존하세요.
