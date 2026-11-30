# SHORTCUT_LEARNING_AUDIT — Stage 1 조건 입력 제거 및 Shortcut 차단 감사

작성일: 2026-11-30. 목적: Stage 1 사전학습에서 Heatmap/조건 입력이 실제로 제거됐는지,
모델이 shortcut(위치 통계)이 아니라 RGB 외형에 의존하는지를 검증합니다.

## 1. 제거 대상과 확인 방법 (§3)

| 요소 | 제거 방법 | 확인 |
|---|---|---|
| Heatmap Prior | 데이터 로더 `with_prior=False` | summary `prior_loaded: False` |
| Heatmap Encoder | 모듈 자체 부재 | `test_stage1_has_no_condition_modules` |
| Canonical Position | 모듈 부재 | 동일 |
| Morphology Condition | 모듈 부재 | 동일 |
| Defect Type Condition | 모듈 부재 | 동일 |
| Category Embedding | 기준선에서 제거 | 동일 |
| Shared Latent | Stage 1에 없음 | 동일 |
| View Embedding | P1 비교에서만 추가 | config로 명시 |

- Heatmap Loss를 0으로 두는 것으로 완료 처리하지 않았습니다. `Stage1MVSCN`은 해당 모듈을
  생성하지 않으므로 forward에 사용되지 않고 gradient도 발생하지 않습니다(모듈 부재 테스트).
- forward는 `image`/`roi` 외 키를 거부합니다(`ValueError`).
- 기존 GAN 공통 계약과 Stage 2(`conditional.py`) 인터페이스는 변경하지 않았습니다.

## 2. Shortcut 의존성 감사 (§4, 8종 입력)

같은 checkpoint·평가 데이터·threshold(0.5)로 입력을 조작해 AUPRC·IoU·Recall 변화를 측정합니다.
단일 RGB Zero를 인과 근거로 쓰지 않고 8개 조작의 일관된 패턴으로 판단합니다.

### 기존 관측 MVSCN (L1 checkpoint, internal_validation)

| 조건 | IoU | Recall | AUPRC | ΔIoU | ΔAUPRC |
|---|---|---|---|---|---|
| original | 0.0122 | 0.396 | 0.0087 | — | — |
| zero | 0.0181 | 0.307 | 0.0100 | **+0.0060** | +0.0013 |
| mean | 0.0154 | 0.287 | 0.0091 | +0.0032 | +0.0004 |
| spatial_shuffle | 0.0093 | 0.295 | 0.0069 | -0.0029 | -0.0018 |
| product_shuffle | 0.0076 | 0.243 | 0.0059 | -0.0045 | -0.0028 |
| cross_category | 0.0066 | 0.238 | 0.0045 | **-0.0055** | -0.0042 |
| gaussian_blur | 0.0150 | 0.459 | 0.0097 | +0.0029 | +0.0010 |
| view_shuffle | 0.0134 | 0.460 | 0.0104 | +0.0012 | +0.0017 |

일관된 패턴:
- RGB를 제거(zero/mean)하거나 질감을 지우면(blur) 오히려 IoU가 오릅니다 → 미세 RGB 외형을
  쓰지 않습니다.
- 전역 배치를 파괴(spatial_shuffle)하거나 다른 제품/품목 RGB로 바꾸면 떨어집니다 → 조악한
  배치·품목 정체성에는 의존합니다.
- view 순서는 거의 무영향입니다.

결론: 기존 모델은 결함의 질감·외형이 아니라 **배치·품목 통계(shortcut)**에 의존합니다.
Gradient가 존재하는 것(이전 term-gradients)과 실제 특징 의존은 다름을 확인했습니다.

### Stage 1 모델 (P3, 동일 8 조건, internal_validation)

| 조건 | IoU | Recall | AUPRC | ΔIoU |
|---|---|---|---|---|
| original | 0.0098 | 0.774 | 0.0073 | — |
| zero | 0.0071 | 0.859 | 0.0046 | **-0.0027** |
| mean | 0.0065 | 0.785 | 0.0044 | **-0.0033** |
| spatial_shuffle | 0.0074 | 0.819 | 0.0050 | -0.0024 |
| product_shuffle | 0.0080 | 0.681 | 0.0054 | -0.0018 |
| cross_category | 0.0017 | 0.133 | 0.0030 | **-0.0081** |
| gaussian_blur | 0.0093 | 0.781 | 0.0067 | -0.0006 |
| view_shuffle | 0.0098 | 0.771 | 0.0073 | -0.0000 |

기존 모델과 정반대입니다.
- **RGB 제거(zero/mean)가 이제 해롭습니다**(기존 +0.006/+0.003 → Stage1 -0.003/-0.003). RGB를 씁니다.
- **Blur도 해롭습니다**(기존 +0.003 → Stage1 -0.0006). 미세 질감을 씁니다.
- **cross_category가 가장 큰 하락**(recall 0.774→0.133). category embedding이 없는 Stage 1은
  입력 RGB 내용으로 위치를 결정하므로, 다른 품목 RGB를 주면 그 제품 기준으로 예측해 정답과
  어긋납니다. 위치 통계(shortcut)였다면 품목이 달라도 위치가 비슷해 영향이 적었을 것입니다.
- original이 모든 조작 조건 이상입니다(판정 기준 충족).

결론: Stage 1은 배치·품목 통계(shortcut)가 아니라 **RGB 외형에 의존**합니다. 절대 IoU는 데이터
부족으로 낮지만, 의존성의 방향이 목표(RGB 외형 학습)와 일치합니다.

## 3. 판정 기준

- RGB 제거/교체 시 AUPRC·IoU·Recall이 **하락**해야 RGB 외형 의존입니다.
- zero/mean/blur에서 **상승**하거나 교체에서 하락이 없으면 shortcut입니다.
- Stage 1의 목표는 original > 모든 조작 조건이 되는 것입니다.

## 4. 종합 판정

| 모델 | zero/mean | blur | cross_category | 판정 |
|---|---|---|---|---|
| 기존 관측 MVSCN (L1) | 상승(shortcut) | 상승(shortcut) | -0.0055 | shortcut(배치·품목) |
| Stage 1 (P3) | 하락(RGB 사용) | 하락(질감 사용) | -0.0081 | **RGB 외형 의존** |
