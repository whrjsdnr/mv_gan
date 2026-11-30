# ARCHITECTURE_ABLATION_REPORT — MV-SCN 아키텍처 ablation 비교

작성일: 2026-11-30. 브랜치: feature/multiview-spatial. DEV_ONLY Fixture(Train18/Val6).
손실은 L1(Weighted BCE 118.358 + Dice)로 고정, 448 해상도·5시점·seed42·150step·평가 정책 동일.
선행 검증: 손실·데이터 문제(`SPATIAL_TRAINING_FAILURE_ANALYSIS.md`, `LOSS_COMPARISON_REPORT.md`)를 먼저
확인한 뒤 아키텍처를 비교했습니다. 각 모듈이 실제 불량 위치 학습에 기여하는지를 봅니다.

## 비교 구조

| 실행 | 변경 | 기여 가설 |
|---|---|---|
| a0_reference | 없음(base8) | 기준(L1과 동일 결과여야 함) |
| a1_base16 | base channel 16 | 용량 증가 |
| a2_highres_skip | 448 고해상도 skip 재융합 | 세부 위치 보존 |
| a3_defect_branch | 224 불량 전용 분기 | 고해상도 불량 특징 직접 경로 |
| a4_deep_supervision | 56/112 보조 지도(0.5) | 중간 해상도 학습 신호 |
| a5_no_fusion | cross-view fusion 제거 | 시점 결합 기여도 |
| a6_no_heat | heatmap encoder 제거 | Train prior 기여도 |

## 결과(validation, threshold 0.5)

| 실행 | 파라미터 | val IoU@0.5 | TP | FP | FN | 판정 |
|---|---|---|---|---|---|---|
| a0_reference | 268,988 | 0.0118 | 4,597 | 376,685 | 7,238 | 기준(L1과 동일, 재현성 확인) |
| a1_base16 | 358,052 | **0.0188** | 9,949 | 516,491 | 1,886 | 용량 증가가 가장 큰 개선 |
| a2_highres_skip | 269,436 | 0.0071 | 3,772 | 522,102 | 8,063 | 이 예산에서는 악화 |
| a3_defect_branch | 269,309 | 0.0076 | 9,233 | 1,197,848 | 2,602 | 재현↑·정밀도↓로 IoU 악화 |
| a4_deep_supervision | 269,038 | 0.0036 | 1,968 | 531,335 | 9,867 | 악화 |
| a5_no_fusion | 268,988 | 0.0066 | 2,716 | 402,590 | 9,119 | fusion 제거 시 악화(기여 확인) |
| a6_no_heat | 268,988 | 0.0125 | 5,124 | 396,661 | 6,711 | heat 제거 시 오히려 소폭 개선 |

- FP/FN 전체는 `runs/spatial/arch_*/summary_step_000150.json`에 있습니다.
- threshold sweep(AUPRC·best IoU)은 `artifacts/spatial/scn/ablation_comparison/`에 추가합니다.

### Threshold sweep(validation)

| 실행 | AUPRC | best IoU(@thr) | 불량 픽셀 확률 | 정상 픽셀 확률 |
|---|---|---|---|---|
| a0_reference | 0.0086 | 0.0118 (0.50) | 0.452 | 0.392 |
| a1_base16 | **0.0279** | **0.0371** (0.60) | 0.427 | 0.370 |
| a2_highres_skip | 0.0053 | 0.0071 (0.50) | 0.433 | 0.379 |
| a3_defect_branch | 0.0065 | 0.0076 (0.50) | 0.512 | 0.439 |
| a4_deep_supervision | 0.0040 | 0.0038 (0.40) | 0.450 | 0.396 |
| a5_no_fusion | 0.0071 | 0.0065 (0.50) | 0.467 | 0.393 |
| a6_no_heat | 0.0088 | 0.0126 (0.50) | 0.456 | 0.393 |

- sweep에서도 base16이 AUPRC 0.028·best IoU 0.037로 유일하게 뚜렷한 개선입니다.

## 해석

- **용량(base16)이 유일하게 뚜렷한 개선**입니다(IoU 0.0118→0.0188, 재현 4,597→9,949). DEV_ONLY
  18제품에서 모델 용량이 병목 중 하나임을 시사합니다. 다만 FP도 늘어(376k→516k) 정밀도는 여전히 낮습니다.
- **cross-view fusion은 위치 학습에 기여**합니다(제거 시 0.0118→0.0066). 전역 제품 벡터 결합이
  시점별 예측을 돕습니다.
- **heatmap encoder는 이 규모에서 기여하지 못합니다**(제거 시 오히려 0.0125로 소폭 개선). Train
  prior(64×64 빈도)가 18제품 DEV_ONLY에서는 위치 신호를 추가하지 못하거나 약한 노이즈로 작용합니다.
  30품목 본 학습에서 다시 평가해야 합니다.
- 고해상도 강화(highres_skip)·불량 분기(defect_branch)·deep supervision은 150step·소규모에서
  이득을 보이지 못했습니다. 추가 고해상도 연산은 최적화를 어렵게 할 수 있으며, 본 학습 예산에서
  재평가가 필요합니다.
- 448/5시점 조건은 모든 실행에서 동일하게 유지했습니다.

## 한계

DEV_ONLY 6개 validation 제품·150step의 작은 예산입니다. 절대 IoU는 낮고(최고 0.0188) 모듈 간
차이도 작아 통계적 확정은 어렵습니다. 이 비교는 본 학습(30품목·장시간) 전의 상대 선별이며,
최종 아키텍처 확정은 30품목에서 base16 중심으로 재검증해야 합니다.
