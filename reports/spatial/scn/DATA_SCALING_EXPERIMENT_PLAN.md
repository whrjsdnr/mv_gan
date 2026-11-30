# DATA_SCALING_EXPERIMENT_PLAN — 데이터 규모별 일반화 검증 계획

작성일: 2026-11-30. 목적: 학습 데이터 규모와 모델 일반화 성능의 관계를 측정합니다.
제품 단위 분할과 공통 30K 정책을 유지합니다.

## 공통 30K 매니페스트 확인

- `manifests/common30k_v1/master_manifest.csv`(SHA256 `97567bf5…`)는 실제 생성·계약 검증을
  마쳤습니다(COMMON_MANIFEST_READINESS). 6,000제품/30,000장, 제품 단위 70/15/15, 141 클래스.
- 준비 DB: `artifacts/spatial/scn/common30k_train_448`(Train 3,386 + 남부 validation 814,
  source Train 풀에서만 구성). Test 4,500장은 학습/prior/모델 선정에 사용하지 않습니다.
- 승인 상태: 생성 규칙은 합의 정책을 따륐. 팀 공유·승인 절차는 사용자가 진행합니다.

## 규모별 subset (실제 생성 완료)

`artifacts/spatial/scn/scaling/`에 품목×정상·불량 층화·digest 순 중첩 subset을 만들었습니다.

| 규모 | 파일 | 제품 | 구성 |
|---|---|---|---|
| 18 | (기존 fixture) | 18 | 3품목 DEV_ONLY |
| 100 | `train_100.json` | 100 | 30품목, NG50/OK50 |
| 300 | `train_300.json` | 300 | 30품목, NG150/OK150 |
| 1,000 | `train_1000.json` | 1,000 | 30품목, NG500/OK500 |
| 4,200 | (전체 Train) | 4,200 | 최종 목표, 사용자 실행 |

- 100⊂300⊂1000 중첩으로 규모 효과를 비교합니다.
- 독립 validation은 `validation_60.json`(internal_validation에서 층화 60제품)으로 고정해 모든
  규모에서 같은 평가 집합을 씁니다.
- pos_weight는 각 규모의 실제 Train 유효 픽셀에서 산정합니다(아래 측정).

## 측정 계획

각 규모에서 Stage 1(검증된 P 구성)을 같은 step·평가 정책으로 학습하고 validation 60제품의
IoU·Recall·AUPRC를 측정합니다. 규모-일반화 곡선을 그려 18제품 과적합이 데이터 부족에서
오는지 확인합니다.

| 규모 | step | val IoU | Recall | AUPRC | 비고 |
|---|---|---|---|---|---|
| 18 | 150 | (기존) | | | 3품목 |
| 100 | 150 | | | | |
| 300 | 150 | | | | |
| 1,000 | 150 | | | | |
| 4,200 | 사용자 실행 | | | | 명령만 제공 |

## 전체 4,200제품 학습 명령 (사용자 직접 실행)

```bash
uv run python -m hcgan.spatial.scn stage1-train \
  --prepared artifacts/spatial/scn/common30k_train_448 \
  --config configs/spatial/stage1/<선택된_P>.yaml \
  --run runs/spatial/stage1_full_4200 --max-steps <예산>
```

- Stage 1은 prior를 요구하지 않으므로 `build-priors` 없이 실행할 수 있습니다.
- 장시간 학습은 사용자가 실행하며, 본 계획은 1,000제품까지의 소규모 비교만 자동 실행합니다.

## 실제 실행 결과

(100/300/1,000 실행 후 채웁니다)
