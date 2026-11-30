# MV-SCN 448 아키텍처와 학습 의미

이름 MV-SCN은 내부 개발명입니다. 새로운 논문 성능을 검증한 모델이 아닙니다.
입력 제품은 원본 Crop에서 직접448로 변환하고 RGB3/ROI1/정규 x/y2를 encoder에 전달합니다.
GT mask/GT 중심점/GT 형태 통계/정상 class ID는 입력하지 않습니다. 같은 Train prior도 자기 관측을 뺍니다.

```mermaid
flowchart TD
  Native[원본 이미지 + 고정 Crop] --> RGB[RGB448 bilinear antialias]
  Native --> ROI[ROI448 nearest / 후보 표면]
  RGB --> High[448 고해상도 skip]
  RGB --> Encoder[224 / 112 / 56 / 28 / 14 경량 CNN]
  ROI --> Encoder
  Prior[원본 전체64 GT prior / Train-only / LOO] --> Align[원본→동일Crop→local64]
  Align --> Heat[concat / CNN / multi-scale]
  Heat --> Encoder
  Cond[외부 형태·정규 anchor / 기본값 사용] --> Bottleneck[시점별14 특징]
  Encoder --> Bottleneck
  Bottleneck --> Tokens[각 시점 전역 벡터 + view embedding]
  Tokens --> Shared[none / mean / max / concat / gated / 선택적5-token attention]
  Shared --> Join[개별 spatial feature + 공통 제품 벡터]
  Bottleneck --> Join
  Join --> Decoder[28 / 56 / 112 / 224 / 448 skip decoder]
  High --> Decoder
  Decoder --> Mask[mask logits448 / spatial logits448]
  Join --> Heads[관측 존재 logit / 좌표·형태 후보 / 특징벡터]
```

기본 Base8: encoder channels8/16/32/64/128. Base16:16/32/64/128/128.
공통 벡터는 각 시점14×14의 전역 평균에서 만들며 다른3D 표면의 같은 픽셀을 정렬해 평균내지 않습니다.
원래 시점별 spatial feature와 skip은 유지합니다. GroupNorm/SiLU/depthwise-separable convolution으로
batch1 FP32/CPU를 지원하며 attention은 기본 off입니다.

모델 출력은 mask/spatial logits448, 관측 가시성, 좌표4개/방향sin·cos 후보, 형태8개 감독가능 항목과
미지정2개, 각 시점128차원 특징벡터입니다. 공간 확률맵은 sigmoid이며 visibility confidence는
Bernoulli entropy 파생값입니다. 보정된 확률/신뢰도가 아닙니다.

## 실제 지도 범위

- 실제 정상/NG RGB의 관측 mask BCE/Dice 및64 cell presence, 주석된 시점 존재 BCE를 학습합니다.
- NG mask 누락은 UNKNOWN으로 모든 해당 지도 손실에서 제외합니다. 그 시점 RGB의 공통 특징 경로는 유지할 수 있습니다.
- mask가 nearest448에서 소실되면 mask loss에서 제외하고 실제 원본64 presence와 관측 존재를 별도로 유지합니다.
- ROI는 검수되지 않은 후보입니다. GT와 충돌할 수 있어 기본 ROI loss는0이며 분석에서 충돌 픽셀을 기록합니다.
- 정규 bbox는 관측 분석값입니다. 동일 불량의 검증된 대응 정답이 없어 production coordinate_valid=False, coordinate loss=0입니다.
- 형태 regression은 실제448 면적/bbox/방향/윤곽 proxy8개만 감독할 수 있습니다. 강도·복합 의미는 정답이 없어 제외합니다.
- 원래 정상 제품에서 지정 불량이 어디에 생겨야 하는지는 정답이 없습니다. 정상 배치/동일 instance 가시성 제어 성능을 주장하지 않습니다.
- 외부 수치/마스크/유형/anchor를 encoding하는 API는 있지만, 실제 Smoke는 고정 기본 조건만 사용했습니다.
  조건 변화에 따른 물리 제어 학습은 미검증입니다. 정답 마스크를 입력해 자기 복사를 학습하지 않았습니다.

## Gradient와 메모리

sequential은 RGB 읽기·encoder 실행을 한 시점씩 수행하면서 공동 graph를 유지합니다.
5시점의 작은 특징/skip과 autograd에 필요한 자료는 한 제품 범위에서 유지되며, 전체 데이터 캐시는 없습니다.
gradient checkpointing은 encoder/decoder 내부 재계산으로 메모리를 줄입니다. accumulation은 제품 단위 손실을 평균냅니다.
공통 token을 detach하거나 시점별로 독립 backward하면 공동 손실과 다른 gradient가 됩니다.
실제 RGB audit와 수치 단위시험을 별도로 실행했습니다. 물리적 대응 정확도 검사는 아닙니다.

## 실험 차이

S0은 기존 규칙/통계 sampler이며 학습을 거부합니다. S1은 image encoder+최소 probe readout,
S2 heat CNN, S3 외부 형태 MLP, S4 view embedding, S5 mean fusion, S6 gated fusion,
S7 관측 visibility head, S8 coordinate 후보 및448 skip decoder로 교체합니다.
기준선에 이미 있는 decoder를 중복 추가하지 않습니다. S8 coordinate는 정답 부재로 미지도입니다.
config는 비교 설계이며 전체 S0~S8 본 실험은 실행하지 않았습니다.

## 손실 비교 및 아키텍처 ablation 확장(2026-11-30)

학습 실패 분석(`reports/spatial/scn/SPATIAL_TRAINING_FAILURE_ANALYSIS.md`)에 따라 다음을 추가했습니다.
공통 계약은 변경하지 않았습니다.

- 손실 옵션(`loss_options`): mask는 bce(pos_weight 포함)/focal, region은 dice/tversky를 선택합니다.
  pos_weight는 실제 Train 유효 픽셀 분포(118.358:1)에서 계산한 값을 config에 명시합니다.
  `weight_schedule`로 마스크 중심 학습 후 보조 항을 여는 단계적 학습(L5)을 지원합니다.
- decoder ablation 옵션: `highres_skip`(448에서 원본 고해상도 특징 재융합), `defect_branch`
  (224 해상도 불량 전용 분기를 mask logit에 합산), `deep_supervision`(56/112 보조 logit과
  `deep_supervision_weight`). 기존 `fusion: none`과 `heat_mode: none`으로 cross-view fusion과
  heatmap encoder 제거 비교가 가능합니다. base channel 8/16은 기존 `base` 옵션입니다.
- checkpoint 정책: `checkpoint_interval`(저장 주기), `checkpoint.pt`(latest), `checkpoint_best.pt`
  (eval_interval 주기의 남부 validation IoU/loss 기준), `checkpoint_keep_last`(최근 N개 보존),
  `checkpoint_min_free_mb`(저장 공간 사전 검증). resume은 기존 provenance 지문 검사를 유지합니다.
- Conditional 확장(`conditional.py`): 정상 제품 특징·시점별 prior·불량 유형·형태·latent에서
  시점별 공간 조건을 생성하는 구조입니다. 정상 배치 지도 정답이 없어 학습 손실은 추가하지
  않았고, 검증되지 않은 시점 대응을 정답으로 쓰지 않습니다.
