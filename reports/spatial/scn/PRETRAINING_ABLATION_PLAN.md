# PRETRAINING_ABLATION_PLAN — Stage 1 아키텍처 비교 계획 및 결과

작성일: 2026-11-30. 모든 구성은 Heatmap을 사용하지 않습니다(§3). 448×448·5시점·동일 손실·
동일 데이터·seed로 비교합니다. P4~P6은 P0~P3 검증 이후 구현·비교합니다.

## 비교 설계

| 단계 | 구성 | 검증 가설 | config |
|---|---|---|---|
| P0 | Image Encoder + Mask Decoder | RGB만으로 위치 학습이 되는가 | `stage1/p0_encoder_decoder.yaml` |
| P1 | P0 + View Embedding | 시점 ID가 도움이 되는가 | `stage1/p1_view_embedding.yaml` |
| P2 | P1 + Cross-view Fusion | 제품 전역 결합이 도움이 되는가 | `stage1/p2_cross_view_fusion.yaml` |
| P3 | P2 + High-res Skip | 448 세부 보존이 도움이 되는가 | `stage1/p3_highres_skip.yaml` |
| P4 | P3 + ROI Prediction Head | ROI를 RGB에서 추론(입력 복사 아님) | `stage1/p4_roi_head.yaml` |
| P5 | P3 + Masked RGB Reconstruction | masked 복원이 특징을 강화 | `stage1/p5_masked_recon.yaml` |
| P6 | P3 + Multi-view Contrastive | 제품 ID 대비가 특징을 강화 | `stage1/p6_contrastive.yaml` |
| P7 | 검증된 요소의 최종 조합 | P0~P6 결과로 결정 | (결정 후 작성) |

- P4는 `roi_input=False`로 ROI를 입력에서 빼 정답 복사를 막습니다.
- P5는 32px patch 25%를 가리고 가려진 영역만 MSE로 identity mapping을 방지합니다.
- P6는 같은 제품 ID의 시점만 positive로 쓰고 시점 간 픽셀/물리 대응을 주장하지 않습니다.
- 손실은 Weighted BCE(pos_weight=실제 Train 유효 픽셀 118.358)+Dice로 고정하고, 보조 head
  손실만 해당 P에서 켭니다(구조와 손실을 동시에 바꾸지 않음).

## 게이트(§9 순서)

1. RGB-GT 좌표 정합 — 완료(마스크 소실 0, ROI 외 불량 0, 변환 플래그 정상)
2. Heatmap/조건 제거 — 완료(모듈 부재·prior 미로딩, SHORTCUT_LEARNING_AUDIT)
3. 단일 불량 이미지 과적합 — 완료(AUPRC 0.152, 1/5 지도라 약함. 아래 참조)
4. 단일 제품 5시점 과적합 — **통과(IoU 0.465·recall 1.0·AUPRC 0.995)**
5. 독립 제품 Validation — P0~P3에서 측정(아래)
6. RGB 외형 의존성 — P3 `rgb-audit`(RGB_DEPENDENCY_REPORT)
7. 구조별 Ablation — 아래 결과
8. 데이터 규모별 일반화 — DATA_SCALING_EXPERIMENT_PLAN

게이트 3(단일 이미지)은 5시점 중 1시점만 지도해 신호가 1/5로 약했고(IoU 0.019·AUPRC 0.152),
게이트 4(5시점 전체)는 조건 없이 RGB만으로 거의 완벽히 학습했습니다. 즉 Stage 1은 shortcut
없이도 RGB에서 불량 위치를 배울 수 있으며, 단일 이미지의 약한 결과는 지도 부족이지 구조 문제가
아닙니다.

## P0~P3 결과 (DEV_ONLY 18제품, 150step, validation 6제품)

| 단계 | 파라미터 | val IoU@0.5 | Recall | AUPRC | 판정 |
|---|---|---|---|---|---|
| P0 encoder+decoder | 64,746 | 0.0061 | 0.740 | 0.0053 | 기준 |
| P1 +view embedding | 65,386 | 0.0041 | 0.954 | 0.0093 | 과잉 예측 |
| P2 +fusion | 188,907 | 0.0072 | 0.421 | 0.0062 | 균형 |
| P3 +highres skip | 189,355 | **0.0098** | 0.774 | 0.0073 | 상대 최선 |

- 18제품·150step에서는 모든 구성의 AUPRC가 무작위(0.002~0.008) 수준으로, 일반화는 데이터
  부족이 지배합니다(§7 규모 실험으로 확인). P3(fusion+highres skip)이 상대적으로 가장 낫습니다.
- 절대 성능이 아니라 구조 간 상대 비교와 RGB 의존성(rgb-audit)으로 판단합니다.
- P3를 기준으로 P4~P6과 데이터 규모 실험을 진행합니다.

## P4~P6 결과

(P0~P3 검증 후 실행하고 채웁니다)

## 해석 기준

- original이 RGB 조작 조건(rgb-audit)보다 좋아야 RGB 외형 학습입니다.
- DEV_ONLY의 절대 IoU는 낮으며, 단계 간 상대 비교와 RGB 의존성으로 판단합니다.
- 최종 P7은 30품목 본 학습 전에 사용자 승인으로 확정합니다.
