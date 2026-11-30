# SPATIAL_TRAINING_FAILURE_ANALYSIS — MV-SCN 불량 위치 학습 실패 원인 분석

작성일: 2026-11-30. 브랜치: feature/multiview-spatial. 모든 수치는 보존된 checkpoint와 로그에서 실제로 측정했습니다.
분석 대상: `runs/spatial/scn_smoke_448_real`(10 step), `runs/spatial/tiny_448_exp01`(100 step), `runs/spatial/pilot_448_exp01`(500 step). DEV_ONLY Fixture(3품목×8제품, Train18/Validation6).

## 요약(결론)

학습 실행은 정상이었으나(gradient·checkpoint·재현성 검증 통과) **모델이 모든 픽셀을 음성으로 예측하는
상태로 붕괴**했습니다. 원인은 (1) 평균 축소 BCE가 극단적 픽셀 불균형(Train 음성:양성=118:1)에서
전부-음성 예측을 최적해로 수렴시키고, (2) 현재 Dice 항의 Gradient가 불량 픽셀당 ~2e-5로 BCE 음성
억제력(~5e-1 합산)에 비해 수백 배 약해 균형을 되돌리지 못하기 때문입니다. 아키텍처·데이터 정합성
결함(마스크 소실, 좌표 불일치, UNKNOWN 오용, visibility 억제)은 실측으로 배제했습니다.

## 1. 관측된 실패 (기존 보고 수치 재확인)

| 실행 | step | val loss | mask IoU | TP/FP/FN | 비고 |
|---|---|---|---|---|---|
| tiny_448_exp01 | 100 | 1.7270 | 0.0 | 0/151/1007 | 소량 FP |
| pilot_448_exp01 | 500 | 1.5844 | 0.0 | 0/0/1007 | 완전 음성 붕괴 |

- 학습 로그(`metrics.jsonl`)에서 mask BCE는 0.53→0.32로 감소했지만 Dice 항은 0.998→0.99998로
  사실상 고정(최소 0.906, step485). BCE 감소는 "모든 확률을 0으로 내리기"의 부산물입니다.
- 참고: dice 가중치 5배 실험(사용자 실행 e1_dice5)도 step135 시점 dice 항 0.997로 동일하게 정체.

## 2. checkpoint별 threshold sweep (실측)

동일 데이터·평가 코드로 10/100/500-step checkpoint를 비교했습니다(`artifacts/spatial/scn/failure_analysis/`).

### Train split (18제품, 유효 70시점)

| checkpoint | AUPRC | best IoU (threshold) | IoU@0.5 | 불량 픽셀 평균 확률 | 정상 픽셀 평균 확률 |
|---|---|---|---|---|---|
| 10 step | 0.0098 | 0.0107 (0.40) | ~0 | 0.417 | 0.395 |
| 100 step | 0.0121 | 0.0134 (0.40) | 0.000017 | 0.391 | 0.368 |
| 500 step | 0.1252 | 0.1247 (0.40) | 0.0002 | 0.309 | 0.273 |

### Validation split (6제품, 유효 27시점)

| checkpoint | AUPRC | best IoU (threshold) | IoU@0.5 |
|---|---|---|---|
| 10 step | 0.0033 | 0.0034 (0.40) | 0.0 |
| 100 step | 0.0032 | 0.0030 (0.40) | 0.0 |
| 500 step | 0.0052 | 0.0065 (0.30) | 0.0 |

- 무작위 기준 AUPRC는 양성 비율과 같습니다(Train 0.0084, Val 0.0022). 500 step의 Train AUPRC
  0.125는 18개 Train 제품의 부분 암기이며 Val AUPRC 0.0052는 무작위 수준입니다.
- 500 step에서 확률 최대값이 Train 0.281/Val 0.275로 0.5에 도달하지 못합니다. 평균 축소 BCE가
  모든 logit을 음수로 밀어 확률 분포 전체가 아래로 압축(보정 실패)되고, 고정 threshold 0.5의
  TP/FP가 0이 됩니다. best threshold를 낮춰도 precision 24%(Train)/0.7%(Val)에 그칩니다.
- 10 step에서는 모든 픽셀 확률이 ~0.4로 균일(초기 상태), 100 step에서 음성 억제가 시작되며
  IoU@0.5가 0으로 붕괴합니다.

## 3. 실패 원인 항목별 검증

| 항목 | 방법 | 결과 |
|---|---|---|
| Mask Logit 분포 | checkpoint 추론 실측 | 평균 10step -0.44 → 100step -0.55 → 500step -0.98로 전체 하락(확률 압축) |
| Sigmoid 확률 분포 | 실측 | 불량/정상 픽셀 평균 확률 차이 0.02~0.03(판별력 없음) |
| ROI 남부/외부 비율 | 실측 | ROI 외부 불량 픽셀 0(정합), 확률은 ROI 남외부 구분 없이 균일 |
| Train/Val 불량 픽셀 비율 | 실측 | Train 0.838%(118:1), Val 0.218%(457:1) — 극단 불균형 확인 |
| 마스크 좌표 정합성 | 변환 플래그·중심 오차 | crop 제거 픽셀 존재 시 UNKNOWN 처리됨, 중심오차는 확률 균일로 무의미 |
| 불량 마스크 소실 | `mask_erased` 전수 | 0건(90시점). 소실에 의한 실패 아님 |
| UNKNOWN 라벨 처리 | 전수 집계 | Train 20/90시점이 UNKNOWN(NG 물마스크)으로 손실 분모에서 정상 제외 |
| 빈 마스크 Dice | 코드+실측 | 빈 정답 15/70시점. 공식 1-(2I+1)/(D+1)은 빈 정답에서 확률 억제 항으로 올바름 |
| Dice 계산 방식 | 수식 분석 | 초기 균일 확률에서 dice≈1-N_pos/100353≈0.999, 픽셀당 gradient ~2/N_pos로 과소 |
| Loss별 Gradient 크기 | 로그 집계 | step500 기준 join 19.9·encoder 31.2로 gradient 자체는 존재(죽지 않음) |
| Visibility Head 억제 | 구조 검사 | visibility는 별도 선형 readout으로 mask logit을 게이트하지 않음(억제 경로 없음) |
| Coordinate Loss=0 원인 | 설정·데이터 | 동일 불량의 검증된 cross-view 대응 정답이 없어 coordinate_valid=False·weight0(의도된 차단) |
| 학습/검증 데이터 구성 | 전수 집계 | Train 15NG+3OK, Val 3NG+3OK. 제품 단위 분리, 교집합 없음 |

## 4. 근본 원인 정량화

- 픽셀당 BCE gradient(평균 축소): 음성 픽셀 합산으로 모든 logit을 아래로 미는 힘이 지배적.
- Dice gradient(불량 픽셀 i): ∂dice/∂p_i ≈ -2·(denom-intersection)/(denom+1)² ≈ -2/100353 ≈ -2e-5.
  N_pos≈400인 시점에서 전체 양성 당기기 ~8e-3 vs BCE 음성 밀기 ~O(0.1~0.5). 수백 배 차이.
- 따라서 가중치 5배(dice×5)로도 균형이 바뀌지 않습니다(e1_dice5 실측이 이를 확인).

### 손실 항별 Gradient 실측(pilot 500-step checkpoint, Train 3제품, `term_gradients.json`)

공유 `image_encoder`에 대한 항별 gradient L1(가중치 적용 후):

| 항 | mask(BCE) | dice | spatial | visibility |
|---|---|---|---|---|
| 가중 gradient L1 | 2.26 | 0.27 | 0.65 | **17.70** |

- dice는 mask BCE의 약 1/10 gradient로 붕괴를 되돌리지 못합니다.
- visibility 항은 weight 0.2에도 불구하고 공유 encoder/join gradient의 최대 기여자입니다
  (image_encoder 88.5·join 75.2 unweighted). 즉 공유 특징은 픽셀 위치가 아니라 시점 존재
  분류에 끌려갑니다. 구조적 게이트는 아니지만 gradient 지배라는 간접 억제가 실측됐습니다.
  L5(마스크 중심 후 보조 항 단계적 추가) 실험이 이 가설을 검증합니다.
- 결론: 손실 구조 문제이며, 데이터 정합성·마스크 소실·UNKNOWN 오용·visibility 억제·좌표 손실은
  원인이 아닙니다. 해결 후보는 pos_weight 기반 Weighted BCE, Focal, Tversky(FN 가중)이고
  이는 `LOSS_COMPARISON_REPORT.md`의 L0~L5 실험으로 검증합니다.

## 5. 학습 실행과 성능의 구분

- 실행 성공: 10/100/500 step 모두 완료, gradient 유한, checkpoint 복원 오차 0, 재현성 해시 일치.
- 성능 실패: 위 표의 IoU/AUPRC. 실행 성공이 성능을 의미하지 않습니다.
- CPU smoke 결과는 GPU 8GB 적합성이나 물리적 사실성을 검증하지 않습니다.

## 6. 후속 조치

1. L0~L5 손실 비교(`configs/spatial/diagnostic/l*.yaml`)로 균형 회복 손실 선택 → `LOSS_COMPARISON_REPORT.md`
2. 단일 제품 과적합으로 학습 가능성 검증 → 같은 보고서
3. 아키텍처 ablation(선택된 손실 위에서) → `ARCHITECTURE_ABLATION_REPORT.md`
4. checkpoint 정책 개선(주기·latest·best·보존·공간 검증)은 `training.py`에 반영
