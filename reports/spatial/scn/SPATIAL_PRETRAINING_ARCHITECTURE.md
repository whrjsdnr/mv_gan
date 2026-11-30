# SPATIAL_PRETRAINING_ARCHITECTURE — MV-SCN 공간 특징 사전학습 구조 재정의

작성일: 2026-11-30. 브랜치: feature/multiview-spatial. 448×448·5시점 공통 인터페이스 유지.

## 1. 연구 방향 정정

MV-SCN의 목적은 히트맵의 위치 통계 학습이 아닙니다. 실제 정상·불량 RGB에서 **제품 구조·표면·
경계·질감·불량 위치·시점별 특징**을 학습하는 것이 공간 특징 사전학습입니다. Heatmap은 사전학습
이후 조걸부 생성 단계에서만 사용합니다. 세 단계를 분리합니다.

| 단계 | 이름 | 입력 | 출력 | 상태 |
|---|---|---|---|---|
| Stage 1 | RGB 공간 특징 사전학습 | 실제 RGB(+선택 ROI) | 시점별 특징·마스크 | 이번 작업 (`stage1.py`) |
| Stage 2 | Heatmap 조걸부 공간 생성 | 정상 특징·prior·유형·형태·latent | 공간 조건 | 기존 `conditional.py` 유지 |
| Stage 3 | Multi-view GAN RGB 생성 | Stage 2 조건 | 불량 RGB | 팀 B (변경 없음) |

Stage 2 모듈(`conditional.py`)과 GAN 공통 계약은 변경하지 않았습니다.

## 2. Stage 1 설계 (`src/hcgan/spatial/scn/stage1.py`)

### 구조적 조건 제거(§3)

`Stage1MVSCN`에는 다음 모듈이 **존재하지 않습니다**(가중치 0이 아니라 클래스에 없음):
heatmap encoder, heatmap 입력 결합, canonical position encoder, morphology encoder/head,
defect type embedding, category embedding(기준선), shared latent. forward는 `image`/`roi`만
받고 다른 키가 오면 실패합니다. 데이터 로더는 `with_prior=False`로 prior를 읽지 않습니다
(`prior_loaded: False`, `heatmap_modules_present: False`를 summary에 기록).

제거 검증: `test_stage1_has_no_condition_modules`(모듈 부재·heat 입력 거부),
`test_stage1_gradient_flows_only_through_rgb_path`(RGB 경로로만 gradient).

### 구성 요소와 ablation 경로

- P0: ImageSpatialEncoder + SpatialConditionDecoder(448 skip)
- P1: + view embedding(시점 ID)
- P2: + cross-view fusion(전역 제품 벡터, 시점 픽셀 정렬 아님)
- P3: + high-resolution skip(448 재융합)
- P4: + ROI 예측 head — ROI 입력을 제거(`roi_input=False`)해 정답 복사를 막고 RGB에서 추론
- P5: + masked RGB 복원 head — 32px patch 25%를 가리고 가려진 영역만 MSE(identity 방지)
- P6: + 제품 대비 head — 같은 제품 ID의 시점을 positive, 과거 제품을 negative로 InfoNCE.
  시점 간 픽셀 대응이나 동일 불량 인스턴스의 물리 대응을 주장하지 않음
- P7: 검증된 요소의 최종 조합(P0~P3 결과 후 결정)

### 손실

mask(Weighted BCE+Dice, pos_weight는 실제 Train 유효 픽셀)만 기본으로 하고, 보조 head 손실
(roi/recon/contrastive)은 해당 P에서만 켭니다. Heatmap·visibility·coordinate·morphology 손실은
Stage 1에 없습니다. 빈 마스크(정상)와 UNKNOWN(NG 물마스크)은 기존 계약대로 구분합니다.

## 3. 학습·평가 경로

- `stage1-train` CLI: prior를 요구하지 않고, checkpoint 정책(latest/best/보존/공간 검증)과
  resume 지문(stage=1로 관측 MVSCN과 구분)을 적용합니다.
- 평가는 독립 internal_validation 제품의 mask IoU/Precision/Recall/AUPRC입니다.
- 검증 순서(§9)는 단계 게이트로 강제합니다: 좌표 정합 → 조건 제거 → 단일 이미지 과적합 →
  단일 제품 5시점 과적합 → 독립 제품 검증 → RGB 외형 의존성 → 구조 ablation → 데이터 규모.
  선행 게이트 실패 시 본 학습으로 진행하지 않습니다.

## 4. 기존 결과와의 관계

기존 관측 MVSCN(heatmap·조건 포함)의 진단(OVERFITTING_ROOT_CAUSE)은 RGB 외형 미사용과
위치 통계 의존을 보였습니다. Stage 1은 그 원인(조건 입력을 통한 shortcut)을 구조적으로 제거한
사전학습입니다. 기존 보고서·진단 기능·Loss·매니페스트는 재사용하며 중복 개발하지 않습니다.

## 5. 한계

- Stage 1의 RGB 특징이 GAN 생성에 유용한지(Stage 3 연결)는 별도 검증이 필요합니다.
- DEV_ONLY 결과는 30품목 일반화를 보장하지 않으며, 데이터 규모별 검증(§7)으로 확인합니다.
