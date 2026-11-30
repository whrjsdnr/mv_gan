# RGB_DEPENDENCY_REPORT — MV-SCN RGB 외형 의존성 측정

작성일: 2026-11-30. 목적: 모델이 불량 위치를 RGB 외형에서 읽는지, 위치 통계(shortcut)에서
읽는지를 8종 입력 조작으로 측정합니다. 측정: `uv run python -m hcgan.spatial.scn rgb-audit`.

## 방법

- 같은 checkpoint·같은 평가 제품·같은 threshold(0.5)로 조걸만 바꿉니다.
- 조건: Original, Zero, Mean, Spatial Shuffle(32px patch 순열), Product Shuffle(다른 제품 RGB),
  Cross Category(다른 품목 RGB), Gaussian Blur(σ8), View Shuffle(시점 순서 순열).
- Gradient 존재 여부와 실제 특징 의존을 구분합니다. Zero 같은 분포 밖 입력의 단일 결과를
  인과 근거로 쓰지 않고, 제거·교체·파괴 조작 전반의 일관된 방향으로 판단합니다.
- 근거 JSON: `artifacts/spatial/scn/rgb_audit/l1_mvscn/state.json`.

## 결과 1: 기존 관측 MVSCN (L1, 150step)

| 조건 | IoU | Precision | Recall | AUPRC | ΔIoU | ΔRecall | ΔAUPRC |
|---|---|---|---|---|---|---|---|
| original | 0.0122 | 0.0125 | 0.396 | 0.0087 | — | — | — |
| zero | 0.0181 | — | 0.307 | 0.0100 | +0.0060 | -0.089 | +0.0013 |
| mean | 0.0154 | — | 0.287 | 0.0091 | +0.0032 | -0.109 | +0.0004 |
| spatial_shuffle | 0.0093 | — | 0.295 | 0.0069 | -0.0029 | -0.101 | -0.0018 |
| product_shuffle | 0.0076 | — | 0.243 | 0.0059 | -0.0045 | -0.153 | -0.0028 |
| cross_category | 0.0066 | — | 0.238 | 0.0045 | -0.0055 | -0.158 | -0.0042 |
| gaussian_blur | 0.0150 | — | 0.459 | 0.0097 | +0.0029 | +0.063 | +0.0010 |
| view_shuffle | 0.0134 | — | 0.460 | 0.0104 | +0.0012 | +0.064 | +0.0017 |

(전체 precision/세부 수치는 근거 JSON 참조)

### 해석

1. **외형 미사용**: RGB를 지우거나(zero/mean) 질감을 흐리게(blur) 합핏도 IoU가 오릅니다.
   결함의 미세 외형이 예측에 기여하지 않습니다.
2. **배치·품목 의존**: 전역 배치 파괴(spatial_shuffle)와 잘못된 제품/품목 RGB 교체는 떨어뜨립니다.
   특히 cross_category가 가장 큰 하락(-0.0055)으로, 품목 정체성이 가장 강한 단서입니다.
3. **시점 순서 무관**: view_shuffle은 거의 영향이 없어 시점 ID보다 내용에 반응합니다(다만 내용이
   외형이 아니라 배치 통계).

기존 모델은 RGB 외형이 아니라 배치·품목 통계로 위치를 추정합니다(shortcut learning).

## 결과 2: Stage 1 모델 (P3, 150step)

| 조건 | IoU | Recall | AUPRC | ΔIoU | ΔRecall |
|---|---|---|---|---|---|
| original | 0.0098 | 0.774 | 0.0073 | — | — |
| zero | 0.0071 | 0.859 | 0.0046 | -0.0027 | +0.085 |
| mean | 0.0065 | 0.785 | 0.0044 | -0.0033 | +0.011 |
| spatial_shuffle | 0.0074 | 0.819 | 0.0050 | -0.0024 | +0.045 |
| product_shuffle | 0.0080 | 0.681 | 0.0054 | -0.0018 | -0.093 |
| cross_category | 0.0017 | 0.133 | 0.0030 | -0.0081 | -0.641 |
| gaussian_blur | 0.0093 | 0.781 | 0.0067 | -0.0006 | +0.007 |
| view_shuffle | 0.0098 | 0.771 | 0.0073 | -0.0000 | -0.003 |

### 해석

1. **RGB 외형 사용**: zero/mean/blur가 모두 IoU를 떨어뜨립니다(기존 모델은 상승). Stage 1은
   RGB의 미세 외형을 실제로 사용합니다.
2. **내용 기반 예측**: cross_category(다른 품목 RGB)에서 recall이 0.774→0.133으로 붕괴합니다.
   category embedding이 없으므로 입력 RGB 내용으로 위치를 결정하기 때문입니다.
3. original이 모든 조작 조건 이상으로, RGB 외형 의존이라는 목표를 만족합니다.

## 판정 요약

| 모델 | RGB 외형 의존 | shortcut | 판정 |
|---|---|---|---|
| 기존 관측 MVSCN (L1) | 없음(zero/blur에서 상승) | 배치·품목 의존 | shortcut |
| Stage 1 (P3) | 있음(zero/blur에서 하락) | 없음(방향 일치) | **RGB 외형 의존** |

- Stage 1의 절대 IoU(0.0098)는 18제품 데이터 부족으로 낮지만, 의존성의 질이 목표와 일치합니다.
  일반화 성능은 데이터 규모 실험(DATA_SCALING_EXPERIMENT_PLAN)으로 별도 확인합니다.

## 한계

- DEV_ONLY 6개 validation 제품·threshold 0.5 기준입니다. AUPRC 병기로 보정 영향을 줄였습니다.
- 조작은 입력 분포를 바꾸므로 절대 수치보다 original 대비 방향(Δ)으로 해석합니다.
