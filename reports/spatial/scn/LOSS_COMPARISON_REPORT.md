# LOSS_COMPARISON_REPORT — MV-SCN 손실 비교 및 단일 제품 과적합 검증

작성일: 2026-11-30. 브랜치: feature/multiview-spatial. DEV_ONLY Fixture(Train18/Val6), 동일 seed42·step·평가 정책.
pos_weight 118.358은 실제 Train 유효 픽셀 분포(`fixture_analysis/pixels`: 양성 117,707 / 유효 14,049,280)에서 계산했습니다.

## 1. 단일 제품 과적합 검증(학습 가능성 게이트)

실제 불량 마스크가 있는 Train 제품 `pcb/NG/HS/S0001`(5시점 모두 불량, 448 기준 924~1263px)을
반복 학습했습니다. 일반화 평가가 아니라 모델·손실의 학습 가능성 검증입니다.

| 실행 | 손실 | step | 단일 제품 mask IoU@0.5 | TP | FP | FN | 해석 |
|---|---|---|---|---|---|---|---|
| overfit_l0 | 기존 BCE+Dice | 200 | 0.444 | 4,674 | 5,080 | 768 | 암기 가능하나 과소 예측 |
| overfit_l1 | Weighted BCE+Dice | 200 | 0.537 | 5,442 | 4,683 | 0 | 재현율 100%, 과잉 예측 |

- 결론: 모델 용량은 불량 위치를 표현할 수 있습니다. 18제품 학습 실패는 용량 부재가 아니라
  다제품 학습 동력(픽셀 불균형·visibility gradient 지배·일반화) 문제입니다.
- 주의: soft dice 항은 배경 확률 질량(448×448 전체의 Σprob)에 지배되어 hard IoU와 크게 다를 수
  있습니다(l0 로그 dice 항 0.982 vs hard IoU 0.444). 보정이 좋지 않다는 뜻입니다.
- 시각화: `artifacts/spatial/scn/overfit_visual/overfit_l1/pcb_NG_HS_S0001_C1.png` 등 5시점.
  왼쪽 원본, 가울데 정답(초록)/예측(빨강)/일치(노랑), 오른쪽 확률 열지도. 불량 선형 흔적에
  예측이 정확히 겹침을 확인했습니다.

## 2. 손실 구조 비교(L0~L5)

동일 데이터·seed·150step·평가 정책으로 비교합니다. L5는 75step까지 마스크 중심(spatial/visibility 0),
이후 보조 항을 엽니다. 평가는 6개 남부 validation 제품, threshold 0.5의 hard IoU입니다.

| 손실 | mask | region | val IoU@0.5 | TP | FP | FN | 판정 |
|---|---|---|---|---|---|---|---|
| L0 | BCE | Dice | 0.0 | 0 | 39 | 11,835 | 전부-음성 붕괴 |
| L1 | Weighted BCE(118.358) | Dice | 0.0118 | 4,597 | 376,685 | 7,238 | 붕괴 회피, 과잉 예측 |
| L2 | Focal(γ2, α0.25) | Dice | 0.0 | 0 | 23 | 11,835 | 붕괴 |
| L3 | Weighted BCE | Tversky(α0.3,β0.7) | 0.0122 | 4,809 | 383,141 | 7,026 | 붕괴 회피, 최다 재현 |
| L4 | Focal | Tversky | 0.0 | 0 | 70 | 11,835 | 붕괴 |
| L5 | Weighted BCE | Dice(75step 후 보조) | 0.0061 | 2,309 | 367,023 | 9,526 | 붕괴 회피하나 재현 낮음 |

- 가중 BCE(L1/L3/L5)만 붕괴를 피했습니다. Focal(L2/L4)은 쉬운 음성의 gradient를 줄여 오히려
  전부-음성 수렴을 유지했습니다. Tversky의 FN 가중(L3)이 재현을 가장 높였습니다(TP 4,809).
- L5(마스크 중심 단계적)은 150step 안에서는 보조 항 학습이 늦어 재현이 낮았습니다. step을 늘리면
  달라질 수 있으나 현 예산에서는 L1/L3이 낫습니다.
- 선택: 후속 ablation은 **L1(Weighted BCE 118.358 + Dice)**를 기본 손실로 사용합니다(L3와 유사하나 단순).
- threshold 0.5 고정의 IoU는 보정이 나쁜 모델을 과소평가하므로, 동일 checkpoint에 대한
  threshold sweep(AUPRC·best IoU)을 `artifacts/spatial/scn/loss_comparison/`에 추가했습니다.

### Threshold sweep(validation, 150step checkpoint)

| 손실 | AUPRC | best IoU(@thr) | precision | recall | 불량 픽셀 확률 | 정상 픽셀 확률 |
|---|---|---|---|---|---|---|
| L0 | 0.0030 | 0.0024 (0.30) | 0.002 | 1.000 | 0.374 | 0.353 |
| L1 | **0.0086** | **0.0118** (0.50) | 0.012 | 0.387 | **0.452** | 0.392 |
| L2 | 0.0038 | 0.0024 (0.30) | 0.002 | 1.000 | 0.396 | 0.372 |
| L3 | **0.0086** | **0.0122** (0.50) | 0.012 | 0.404 | **0.454** | 0.393 |
| L4 | 0.0027 | 0.0023 (0.30) | 0.002 | 1.000 | 0.389 | 0.370 |
| L5 | 0.0063 | 0.0061 (0.50) | 0.006 | 0.193 | 0.446 | 0.393 |

- 붕괴한 L0/L2/L4는 best threshold를 낮추면 recall 1.0이 되지만 precision 0.2%의 사실상 전부-양성
  예측입니다. 가중 BCE(L1/L3)만 불량 픽셀 확률을 정상보다 의미 있게 높였습니다(0.45 vs 0.39).
- 150step·6개 validation 제품의 DEV_ONLY 한계에서 절대 수치는 낮습니다. 이 실험의 목적은
  상대 비교이며, 가중 BCE 계열이 유일하게 위치 신호를 학습했음을 확인했습니다.
- 150step은 짧은 예산입니다(18제품 기준 ~8 epoch). 가중 BCE 계열은 붕괴를 피했지만 정밀도가
  낮아(과잉 예측) 실용 수준은 아니며, 이는 후속 본 학습(30품목·장시간)의 과제입니다.

## 3. 극단 가중치 불안정성

- pos_weight 118은 극단값입니다. L1/L3/L5에서 gradient 폭주·NaN 여부를 실측으로 확인합니다.
- 빈 마스크(정상 제품 15/70 유효시점)는 영역 손실에서 예측 확률을 0으로 누르는 항으로 작동하고,
  UNKNOWN(NG 물마스크 20/90시점)은 손실 분모에서 제외합니다. 두 경우를 구분해 처리합니다.
- 단위 시험: `test_loss_variants_have_finite_gradients`, `test_empty_mask_dice_and_tversky_push_probability_down`,
  `test_loss_options_reject_extreme_or_invalid_values`(pos_weight≤0 또는 >10000 거부).
